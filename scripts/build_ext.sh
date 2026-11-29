#!/usr/bin/env bash
# Build exl3xpu/_C.so (SYCL/ESIMD torch op library). JIT (spir64) device code: the kernels are
# finalised by the Level Zero driver's IGC on first launch and cached.
# No `set -u`: the oneAPI env scripts reference unset vars without defaults
# (compiler/latest/env/vars.sh:258 OCL_ICD_FILENAMES) and abort the shell under -u.
set -eo pipefail
cd "$(dirname "$0")/.."
# Resolve torch paths BEFORE any oneAPI environment is active: setvars puts
# that tree's libs on LD_LIBRARY_PATH, and in the 0.31 image (which also carries
# the 2026.1 SYCL runtime, libsycl.so.9 needing ur@LIBUR_LOADER_0.12) that makes
# `import torch` resolve the older libur loader and die. icpx is the only
# consumer that needs the oneAPI environment.
T=$(python3 -c "import torch,os;print(os.path.dirname(torch.__file__))")

# --- SYCL runtime selection (fail loud on ambiguity) --------------------------
# A process may carry only ONE SYCL host runtime. Two libsycl majors (.so.8 2025.3
# + .so.9 2026.1) each open their own Level Zero context, and the first kernel
# submit through the older one segfaults in device_impl::getCurrentDeviceTime
# (observed 2026-11-27 on the kebab-x5 B70 canary: crash in exl3_linear right
# after torch.compile finished, engine boot otherwise clean).
# 0.31 bases ship torch built against the 2026.1 runtime (libsycl.so.9 in
# /opt/venv/lib). Detect it and link _C.so against it. The oneDNN fused-scale
# int8 GEMM path must be dropped in that world: libdnnl (2025.3 tree) NEEDs
# libsycl.so.8 and would re-introduce the second runtime.
SYCL_RT=""
if [ -f /opt/venv/lib/libsycl.so.9 ]; then
  SYCL_RT=/opt/venv/lib
  EXL3_NO_DNNL=1
elif [ -f /opt/venv/lib/libsycl.so.8 ]; then
  SYCL_RT=/opt/venv/lib
fi
RT_LINK=""
if [ -n "$SYCL_RT" ]; then
  [ -f $SYCL_RT/libsycl.so ] || { echo "build_ext.sh: $SYCL_RT/libsycl.so.N present but no libsycl.so symlink" >&2; exit 1; }
  RT_LINK="-L$SYCL_RT -Wl,-rpath,$SYCL_RT"
fi

# --- compiler selection --------------------------------------------------------
# Host code must be compiled against headers of the runtime it links: the ESIMD
# submission ABI (queue::submit_with_event_impl, handler::setKernel*, the
# exception ctor) changed between 2025.3 and 2026.1.
#   mode 4: EXL3_TC set: self-built SYCL 7.0 toolchain (intel/llvm @ 59bccf31,
#           the exact source state of the wheel runtime 2026.1.1.20260724).
#           Standalone: no oneAPI setvars, headers from $EXL3_TC/include, and
#           the link driver pointed at the wheel runtime via SYCL_LIB_DIR so
#           -lsycl (same soname libsycl.so.9) resolves there, not in the
#           toolchain's own lib/.
#   mode 3: /opt/intel/oneapi-2026 (genuine 2026.1 toolkit) present:
#           icpx 2026.1 + true 2026.1 headers, linked against the wheel runtime
#           (same soname libsycl.so.9).
#   mode 2: .so.9 world without the 2026.1 toolkit: 2025.3 compiler + the wheel
#           headers at /opt/venv/include. KNOWN BROKEN (verified 2026-11-27/28):
#           the wheel header tree is mixed — old sycl/ internal ABI + new
#           unified-runtime/ refs — so it emits 6 legacy sycl symbols AND 19
#           ur*Exp@LIBUR_LOADER_0.12 undefined refs. Kept for reproducibility;
#           the result fails at load_library.
#   mode 1: .so.8 / no venv runtime: original 2025.3 world, oneDNN allowed.
TK=/opt/intel/oneapi-2026
SETVARS=/opt/intel/oneapi/setvars.sh
CC_RPATH=/opt/intel/oneapi/compiler/2025.3/lib
SYCL_INC=""
ICPX_BIN=icpx
SETVARS_SRC="source $SETVARS --force >/dev/null 2>&1 || true"
SYCL_LIB_DIR_SRC=""
if [ -n "${EXL3_TC:-}" ]; then
  [ -d $EXL3_TC/include/sycl ] || { echo "build_ext.sh: EXL3_TC=$EXL3_TC set but no $EXL3_TC/include/sycl (toolchain not installed?)" >&2; exit 1; }
  [ -n "$SYCL_RT" ] || { echo "build_ext.sh: mode 4 (EXL3_TC) requires the wheel runtime world (/opt/venv/lib/libsycl.so.9); SYCL_RT unset" >&2; exit 1; }
  ICPX_BIN=$EXL3_TC/bin/icpx
  [ -x "$ICPX_BIN" ] || { ICPX_BIN=$EXL3_TC/bin/dpclang++; [ -x "$ICPX_BIN" ] || { echo "build_ext.sh: no executable icpx or dpclang++ under $EXL3_TC/bin" >&2; exit 1; }; }
  echo "build_ext.sh: mode 4 self-built compiler: $ICPX_BIN"
  SYCL_INC="-I$EXL3_TC/include"
  [ -d $EXL3_TC/include/unified-runtime ] && SYCL_INC="$SYCL_INC -I$EXL3_TC/include/unified-runtime"
  SVML_TC=$(find $EXL3_TC/lib -maxdepth 1 -name 'libsvml.so*' 2>/dev/null | head -1)
  [ -n "$SVML_TC" ] || echo "build_ext.sh: warn: no libsvml.so* under $EXL3_TC/lib (link may fail if the driver requires it)" >&2
  CC_RPATH=$(dirname ${SVML_TC:-$EXL3_TC/lib/libplaceholder})
  SETVARS_SRC=""
  SYCL_LIB_DIR_SRC="export SYCL_LIB_DIR=$SYCL_RT"
  EXL3_NO_DNNL=1
elif [ -d $TK ]; then
  TKCOMP=$(ls -d $TK/compiler/2026.* 2>/dev/null | sort -V | tail -1)
  [ -n "$TKCOMP" ] || { echo "build_ext.sh: $TK present but no $TK/compiler/2026.* tree" >&2; exit 1; }
  [ -f $TK/setvars.sh ] || { echo "build_ext.sh: $TK present but no $TK/setvars.sh" >&2; exit 1; }
  [ -f $TKCOMP/include/sycl/sycl.hpp ] || { echo "build_ext.sh: no $TKCOMP/include/sycl/sycl.hpp (unexpected toolkit layout)" >&2; exit 1; }
  echo "build_ext.sh: toolkit compiler: $TKCOMP"
  SETVARS=$TK/setvars.sh
  SYCL_INC="-I$TKCOMP/include"
  [ -d $TK/unified-runtime/include ] && SYCL_INC="$SYCL_INC -I$TK/unified-runtime/include"
  SVML=$(find $TKCOMP/lib -maxdepth 1 -name 'libsvml.so*' 2>/dev/null | head -1)
  [ -n "$SVML" ] || { echo "build_ext.sh: no libsvml under $TKCOMP/lib (unexpected compiler layout)" >&2; exit 1; }
  CC_RPATH=$(dirname $SVML)
  EXL3_NO_DNNL=1
elif [ -n "$SYCL_RT" ] && [ -d $SYCL_RT/include/sycl ]; then
  SYCL_INC="-I$SYCL_RT/include"
fi

# oneDNN (oneAPI) for the fused-scale int8 prefill GEMM, when present
D=/opt/intel/oneapi/dnnl/latest
DNNL_FLAGS=""; DNNL_LIBS=""
if [ -f $D/include/oneapi/dnnl/dnnl_sycl.hpp ] && [ -z "${EXL3_NO_DNNL:-}" ]; then
  DNNL_FLAGS="-DEXL3_DNNL -I$D/include"; DNNL_LIBS="-L$D/lib -Wl,-rpath,$D/lib -ldnnl"
fi

echo "build_ext.sh: compiler=$ICPX_BIN sycl_inc=${SYCL_INC:-none} runtime=${SYCL_RT:-none} dnnl=${DNNL_LIBS:-off}"

# The oneAPI setvars.sh must not be sourced (or its env imported) in this shell:
# it aborts on unset vars under set -u and returns 250 on any warning, which
# set -e would treat as a build failure. Run the whole icpx invocation in a
# subshell that has sourced it; only icpx's exit code and /tmp/icpx.log cross
# the boundary.
#
# Two stages: compile with icpx -fsycl, then a plain icpx link. The -fsycl link
# driver would inject its own -lsycl search path ahead of ours; with an explicit
# link we control -L ordering, so $SYCL_RT (torch's runtime world) wins and the
# recorded NEEDED entry is the single runtime for the process.
bash -c "
  set -eo pipefail
  $SETVARS_SRC
  $SYCL_LIB_DIR_SRC
  # torch >=2.14 headers (ATen/core/TensorBase.h requires-clauses) need C++20
  $ICPX_BIN -fsycl -fsycl-targets=spir64 -O3 -ffast-math -fPIC -std=c++20 \
    -fsycl-device-code-split=per_kernel -D_GLIBCXX_USE_CXX11_ABI=1 ${EXL3_FLAGS:-} $DNNL_FLAGS \
    -I csrc $SYCL_INC -I$T/include -I$T/include/torch/csrc/api/include \
    -x c++ csrc/exl3_ops.sycl -x none -c -o /tmp/exl3_ops.o \
    > /tmp/icpx.log 2>&1
  $ICPX_BIN -shared /tmp/exl3_ops.o -o ${EXL3_OUT:-exl3xpu/_C.so} \
    $RT_LINK -L$T/lib -Wl,-rpath,$T/lib -Wl,-rpath,$CC_RPATH \
    -lsycl -lc10 -ltorch -ltorch_cpu -lc10_xpu -ltorch_xpu $DNNL_LIBS \
    >> /tmp/icpx.log 2>&1
" || { echo "build_ext.sh: icpx failed (tail of /tmp/icpx.log):" >&2; tail -40 /tmp/icpx.log >&2; exit 1; }
# Fail loud if the intended runtime did not win: NEEDED must match the detected
# runtime major exactly.
if [ -n "$SYCL_RT" ]; then
  need=$(readelf -d ${EXL3_OUT:-exl3xpu/_C.so} | grep NEEDED | grep -o 'libsycl\.so\.[0-9]*' | head -1)
  want=$(basename $SYCL_RT/libsycl.so.9 2>/dev/null || basename $SYCL_RT/libsycl.so.8)
  [ "$need" = "$want" ] || { echo "build_ext.sh: SYCL runtime mismatch: NEEDED=${need:-none} want=$want" >&2; exit 1; }
  echo "build_ext.sh: _C.so SYCL runtime: $need (single-runtime OK)"
fi
grep -E "error" /tmp/icpx.log || true
ls -la ${EXL3_OUT:-exl3xpu/_C.so}
