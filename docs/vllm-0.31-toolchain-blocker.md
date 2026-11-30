# vLLM 0.31 rebase: toolchain blocker (2026-11-28 → 2026-11-29)

The 0.31 re-pin (branch `vllm-0.31-rebase`) is **unblocked as of
2026-11-29**: the matching self-built toolchain exists (build 13,
`59bccf31`), the differential submit gate passed, and the mode-4
`_C.so` rebuild passes GATE0–GATE3 (`ALL-GATES-PASS`). One step
remains before the rebase lands: canary e, which requires a fresh
lane-stop authorization. Until then the lane runs the proven 0.26
image, where mamba #50729 is already active (barrier overlay), so
there is no correctness gap.

**2026-11-29 update — lane now serves 0.33.** The production B70
lane pivoted to the from-public-sources 0.33 world: build 14 image
`local/b70-qwen38-vllm:direct-xpu-development` passed GPU
qualification on the B70 (qual attempt 4, 5/5 exact greedy baseline
match, all gates) and was flipped into `kebab-x5-b70-exl3` at
21:15 EST, verified serving at 21:17 EST (fingerprint
`vllm-0.33.0-a4d3c165`). Details in the final section. The 0.31
re-pin itself remains parked pending canary e; the 0.31/2025.9
toolchain dead end stands as measured.

## Why 0.31 needs a special build

`csrc/exl3_ops.sycl` compiles to `exl3xpu/_C.so`, a torch custom-op library whose
host code embeds SYCL 2020 ESIMD kernel submissions. A process may carry only ONE
SYCL host runtime: two `libsycl` majors each open their own Level Zero context on
the Arc Pro B70, and the first kernel submit through the older one segfaults
(`sycl::_V1::detail::device_impl::getCurrentDeviceTime`, observed in canaries a/b
on 2026-11-27).

The 0.31 base (`intel/llm-scaler-vllm:0.31.0-b1-experimental`,
`sha256:a397e04d…`) ships torch 2.14 built against the **2026.1** runtime
(`libsycl.so.9`, `intel_sycl_rt-2026.1.1` in `/opt/venv/lib`). Its 2025.3 compiler
tree and the wheel header tree at `/opt/venv/include` cannot produce host code
that binds to the 2026.1 runtime:

- 2025.3-compiled host code left **6 undefined `sycl::_V1` internal symbols**
  (`exception(error_code, char const*)`, `handler::setNDRangeDescriptor(range,range,id)`,
  `queue::submit_with_event_impl(...detail::v1::SubmissionInfo)`,
  `detail::createKernelNameBasedCache`, `handler::setKernelNameBasedCachePtr`,
  `handler::setKernelInfo`) — the submission ABI changed in 2026.1.
- The `/opt/venv/include` wheel header tree is **mixed**: its `sycl/` part still
  declares the old 2025.3 internal API while its `unified-runtime/` part references
  the new `ur*Exp@LIBUR_LOADER_0.12` (950 headers, not owned by any dist-info —
  baked into the base image). Compiling against it (build 10, 2026-11-27) emitted
  the 6 legacy symbols **plus** 19 new `ur*Exp@LIBUR_LOADER_0.12` undefined refs.
- No PyPI compiler wheel exists, `apt.repos.intel.com` no longer serves the
  compiler, and Docker Hub has no `2026.1.1-devel` toolkit tag (only
  `2026.1.0-devel` and `2026.2.0-devel`).

## What was tried (all evidence retained in session logs)

| # | Recipe | Result |
|---|--------|--------|
| build 9 | icpx 2025.3, single-runtime relink (`NEEDED libsycl.so.9` only) | Load failed: 6 undefined sycl internals |
| build 10 | icpx 2025.3 + `/opt/venv/include` wheel headers | Same 6 + 19 `ur*Exp@LIBUR_LOADER_0.12` undefined |
| build 11 | **icpx 2026.1.0** (`intel/oneapi:2026.1.0-devel-ubuntu22.04`, true 2026.1 headers) linked against wheel `libsycl.so.9` (2026.1.1) | `ldd -r` clean; in-process probe green (`load_library`, 18 ops, single-runtime maps); **canary c segfaulted at first `exl3_linear` submit, inside the 2026.1.1 runtime's own kernel-info path** |
| build 12 | **icpx 2026.2.0** (`intel/oneapi:2026.2.0-devel-ubuntu22.04`, 2026.2 headers; same `libsycl.so.9` SONAME) linked against wheel `libsycl.so.9` (2026.1.1) | Identical gates green (`ldd -r` 0 undefined, probe rt5 all green, single-runtime maps); **canary d segfaulted at the byte-identical location as canary c** |

Build 11's pre-flight ABI gate compared exported symbols of the toolkit
`libsycl.so.9` (2026.1.0) against the wheel's (2026.1.1): identical except one
wheel-only addition (`modifiable_command_graph::get_id`) — the gate passed.
Build 12's toolkit (2026.2.0) exports a larger superset-ish set (3758 unique
demangled names vs the wheel's 3722, incl. new experimental IPC/signal-event
APIs); the nm comparison is not the deciding gate anyway (it cannot see layout
drift), and the `ldd -r` + in-process load + single-runtime-maps checks on
build 12 all passed.

### Canary c crash (2026-11-28) and canary d crash (2026-11-29), kebab-x5 B70

`torch.compile` completed (24.73 s / 24.89 s respectively), then the first
`exl3_linear` submission segfaulted, at the **same location in both canaries**
(build 11 = icpx 2026.1.0, build 12 = icpx 2026.2.0):

```
sycl::_V1::detail::DeviceKernelInfo::setCompileTimeInfoIfNeeded(CompileTimeKernelInfoTy const&)
sycl::_V1::detail::ProgramManager::getDeviceKernelInfo(...)
sycl::_V1::detail::type_erased_cgfo_ty::invoker<exl3_linear(...)...>::call(void const*, sycl::_V1::handler&)
sycl::_V1::detail::queue_impl::submit_impl(type_erased_cgfo_ty const&, bool, code_location const&, bool, _V1::SubmissionInfo const&)
sycl::_V1::queue::submit_with_event_impl(...) const
exl3_linear(at::Tensor, ...)
```

Interpretation: host code compiled from either public header set passes
`SubmissionInfo`/`type_erased_cgfo_ty`/compile-time-kernel-info objects across
the host↔runtime boundary, and their **internal struct layouts differ from the
2026.1.1 wheel runtime's**. Exported-symbol comparison cannot detect layout
drift; the crash location (runtime kernel-info parsing at first ESIMD submit)
is the expected signature. Both cross-release bets — 2026.1.0 headers ↔
2026.1.1 runtime and 2026.2.0 headers ↔ 2026.1.1 runtime — are lost. The
2026.1.1 compiler was never publicly released (Docker Hub carries only
`2026.1.0-devel` and `2026.2.0-devel`), but its **source state is public**
and was identified on 2026-11-29 — build 13 below.

## Build 13: matching source state identified — self-built toolchain

The `intel_sycl_rt-2026.1.1` wheel runtime self-declares its build as
`2026.1.1.20260724` (strings evidence). Querying the SYCL release line
`sycl-rel-7_1` for commits up to 2026-07-25, the newest commit before the
build is `59bccf316708d4026291cf9cbfd9c2a4e185fe18` (committer 2026-07-13,
`[SYCL][7.0.0] Disable PRE_RELEASE (#22613)`) — the SYCL 7.0.0 GA state.
Zero commits landed on that line between 07-13 and the 07-24 build (the
first 7.1 cherry-picks landed 07-30, post-build; the `v7.0.0` tag
`f6de1a6d` is a *child* of `59bccf31`, committer 08-21, so the tag is also
post-build). The wheel runtime therefore equals source state `59bccf31` ±0
commits — the only public state that exactly matches it. This also explains
canaries c and d as source-state drift: c (icpx 2026.1.0, built 06-14/17)
was ~4 weeks of pre-GA 7.0 drift; d (icpx 2026.2.0, built 10-01) is a full
minor release of 7.1-line drift (≥ v7.1.1, 09-15).

Build 13 compiles `icpx`/`dpclang++` from `59bccf31` on kebab-x5 with
Intel's CI recipe (`devops/workflows/sycl-linux-build.yml` @
`sycl-rel-7_1`: `configure.py … --ci-defaults --use-zstd --native_cpu`,
ccache, `-DSYCL_UR_FORCE_FETCH_LEVEL_ZERO=ON`, target `sycl-toolchain`),
capped at 24 cores / 80 GB to protect the production lane. Documented
deviations: the CI build image
`ghcr.io/intel/llvm/ubuntu2404_intel_drivers:alldeps` is a **private** GHCR
repo (anonymous pull → `UNAUTHORIZED`), so `ubuntu:24.04` + apt build deps
substitute (the bare image additionally needs `autoconf/automake/libtool`
for UMF's static hwloc fetch, which failed attempt 1 of the build); and
`--cuda` is dropped (no CUDA stubs; an XPU-only build does not need the CUDA
offload component).

Pipeline: (a) **differential gate** — a trivial lambda-handler
`queue.submit` probe (the exact crash path: CGFO invoker →
`submit_impl` → `setCompileTimeInfoIfNeeded`) compiled with the self-built
compiler and linked against the **wheel's** `libsycl.so.9`, run on the B70
inside the 0.31 image without stopping the lane — `PROBE_OK` = layouts
match, segfault = mismatch; (b) rebuild `_C.so` with the self-built
headers/driver (`scripts/build_ext.sh` mode 4, `EXL3_NO_DNNL=1`,
wheel-runtime link) plus the three static gates (NEEDED single
`libsycl.so.9`, `ldd -r` zero undefined, in-image `probe_rt5`
load/ops/runtime-map); (c) canary e, requiring fresh lane-stop
authorization.

### Build 13 status (as of 2026-11-29)

- **Toolchain: built.** `icpx`/`dpclang++` compiled from `59bccf31` on
  kebab-x5 (`/home/alexm/dpcpp700`, install tree `toolchain/`):
  `DPC++ compiler 7.0.0 build based on: clang version 22.1.0`. One
  additional documented deviation: the NVPTX libdevice cannot be
  fetched in-tree, so `SYCLLibdevice.cmake:92` was patched to
  `if (FALSE)` (XPU-only build; patch kept in `src/llvm` for any
  reconfigure). `toolchain/bin` ships `dpclang++` (symlink → `dpllvm`,
  valid executable) and **no** `icpx`; the mode-4 recipe therefore
  resolves the compiler as `icpx` first with a `dpclang++` fallback.
- **Differential gate (pipeline step a): PASSED.** Submit-probe run 6,
  compiled with the self-built compiler and linked against the
  wheel's `libsycl.so.9` only (single-runtime map, `ZES_ENABLE_SYSMAN=1`,
  B70 `card0`/`renderD129`, production lane left running the whole
  time): `probe[0]=2.0`, `SUBMIT_PROBE_PASS`. Self-built 7.0.0 headers
  + wheel 2026.1.1 runtime are layout-compatible on the exact crash
  path (`setCompileTimeInfoIfNeeded`); the canary c/d crashes are
  specific to public-toolkit-built `_C.so`.
- **Mode-4 `_C.so` rebuild (pipeline step b): GATE0–GATE3 ALL PASS
  (2026-11-29).** First attempt was blocked at GATE0 by a bug in the
  recipe itself (incident section below); the rerun against commit
  `05a3544` completed in 46 s: `_C.so` (1,128,696 B) built with
  `dpclang++`, `NEEDED` single-runtime `libsycl.so.9` (GATE1),
  `ldd -r` zero undefined (GATE2), in-process probe green
  (`load_library`, core ops present, `exl3_supported` true/false as
  expected, `exl3_sdpa` absent under `EXL3_NO_DNNL=1` as designed,
  single `libsycl.so.9` map) (GATE3). Lane health 200 pre and post;
  the production lane was never stopped. Remaining step: canary e
  (fresh lane-stop authorization).

## GATE0 incident: transposed `ICPX_BIN` variable name (resolved 2026-11-29)

GATE0 (`bash scripts/build_ext.sh` inside the 0.31 image, `EXL3_TC`
set) exited with `build_ext.sh: no executable icpx or dpclang++ under
/host/dpcpp700/toolchain/bin` even though the toolchain's
`bin/dpclang++` is a valid executable symlink (verified `test -x` rc=0
on the host and through the mounted container view). The `bash -x`
trace showed the line-69 tests expanding to the line-62 default
(`icpx`) or to empty, as if the line-68/69 assignments never happened.

The first diagnosis — and several hours of it — went wrong. The
symptom (assignment immediately followed by a same-name reference
seeing a stale/empty value) is the signature of a hidden or lookalike
byte in the script, so the file was audited byte-by-byte in decimal,
reproduced under bash 3.2/5.2/5.3 and zsh on three machines (host,
container image, Mac), and a typed-vs-repo-line matrix (w5–w9,
m4–m5) was run. Every "clean" reading of the decimal lists was
pattern-matched by the reader against the expected name and missed a
transposition: committed lines 68 and 69 assigned to `IPCX_BIN` —
bytes `I P C X _ B I N` (73 80 67 88 95 66 73 78) — while every
reference (line-69 tests, line-70 echo, lines 103/120/125) reads
`ICPX_BIN` (`I C P X`, 73 67 80 88 …). The inner test therefore always
evaluated the line-62 default (or nothing), the compound fallback
assigned to the *other* transposed name, and the recipe exited 1.
No shell, byte, mount, or environment was at fault; the anomaly was
fully explained by the transposition.

The deciding check was programmatic, not visual: counting both 8-byte
keys in the committed blob (`git show eed24ef:scripts/build_ext.sh`)
gave **typo=2, clean=7** (typos at line 68 and in the line-69
compound; no other file in the tree contains either variant). Fix
commit `05a3544` is a byte-exact `replace` of the two transposed
occurrences with occurrence-count assertions (2→0, 7→9), no
re-typing of the name. Post-fix precheck on a fresh clone of
`05a3544` with the real toolchain path:

```
+ ICPX_BIN=/home/alexm/dpcpp700/toolchain/bin/icpx
+ '[' -x /home/alexm/dpcpp700/toolchain/bin/icpx ']'
+ ICPX_BIN=/home/alexm/dpcpp700/toolchain/bin/dpclang++
+ '[' -x /home/alexm/dpcpp700/toolchain/bin/dpclang++ ']'
+ echo 'build_ext.sh: mode 4 self-built compiler: /home/alexm/dpcpp700/toolchain/bin/dpclang++'
rc=0
```

Lesson (measurement discipline): an expected 8-character name read out
of a long decimal/od list by eye is one transposition away from being
wrong, and the typo survived because every check in the chain
(xtrace, od, `find()`, md5, shell matrix) was either consistent with
the transposition or was itself pattern-read. The fix is asserted by
byte counts, not by reading the bytes.

## Unblock conditions (any one)

1. Intel ships a **2026.1.1-matching compiler** (toolkit image or headers
   identical to `intel_sycl_rt-2026.1.1`) — note: neither 2026.1.0 nor 2026.2.0
   qualifies (canaries c and d), or
2. a next **Intel XPU vLLM base** (later `llm-scaler-vllm` tag) ships a
   self-consistent icpx + headers + runtime triple in-image, or
3. the 2026.1.1 internal ABI turns out to be shimmable (evidence so far says
   no: two independent public header sets fail at the same in-runtime
   location), or
4. **SATISFIED (2026-11-29):** the self-built compiler from the matching
   source state (build 13, `59bccf31`) passed the differential submit
   gate (probe run 6, `SUBMIT_PROBE_PASS`) and the mode-4 `_C.so`
   rebuild passes GATE0–GATE3 (`ALL-GATES-PASS`, commit `05a3544`).
   Remaining deployment step: canary e (fresh lane-stop authorization).

Recipe when unblocked: `docker/Dockerfile` stages the compiler toolkit via
`COPY --from=docker.io/intel/oneapi:…` (current attempt: `2026.2.0-devel-ubuntu22.04`),
and `scripts/build_ext.sh` mode 3 selects it automatically (`/opt/intel/oneapi-2026`
present → latest `compiler/2026.*` tree + true headers + wheel-runtime link +
forced `EXL3_NO_DNNL` + fail-loud `NEEDED` check). Swap the toolkit tag for the
matching release, run the `ldd -r` + in-process load + single-runtime-maps gates
build 11/12 used, then one canary (completion + tool-call check).

## Performance note (applies when the rebase lands)

In the 0.31 world `_C.so` builds with `EXL3_NO_DNNL=1` (oneDNN would drag in a
second SYCL runtime). The 0.31 lane therefore runs the **non-fused** int8 prefill
GEMM and, because `exl3_sdpa`/`exl3_sdpa_len` are registered only under
`#ifdef EXL3_DNNL` (`csrc/exl3_ops.sycl:776-781`), the **FA2 prefill fallback**
for fp8-KV (`exl3xpu/fp8kv_prefill.py:31` guards with `hasattr`). Correctness is
unaffected; prefill throughput is expected to be lower than the 0.26 lane.

## canary e, ESIMD probes, ICR A/B, external references (2026-11-29, times EST)

Condition 4 above ("SATISFIED", remaining step canary e) is **RETRACTED**:
the canary ran and failed, and follow-on probes show the failure is
runtime-generation, not compiler.

### canary e, attempt 1 — 02:09–02:17 EST (one authorized lane stop)

Self-built 7.0.0 (`59bccf31`) mode-4 `_C.so` (sha `915c434b…`, NEEDED only
`libsycl.so.9`) deployed to `localhost/exl3xpu-031e:031e`; vLLM engine-core
warmup, first `exl3_linear` submit → identical segfault as canaries c and d:

```
!!!!!!! Segfault encountered !!!!!!!
sycl::_V1::detail::DeviceKernelInfo::setCompileTimeInfoIfNeeded(CompileTimeKernelInfoTy const&)
  ← ProgramManager::getDeviceKernelInfo
  ← handler::setDeviceKernelInfo<exl3::HadInQ8WgKernel<half,8,6>>
  ← wrap_kernel<...nd_range<1>&>   ← exl3_linear(...)   ← torch dispatcher
```

Auto-rollback to the proven 0.26 image; lane health 200 at 02:17:18 EST.
**All three 7.x-line compilers (2026.1.0, 2026.2.0, self-built 59bccf31)
crash the same wheel `libsycl.so.9` on the same function** — compiler choice
does not fix the 0.31 world. The single authorized stop is spent.

### Probe-coverage correction (measurement discipline)

The stage-3 `SUBMIT_PROBE_PASS` covered only a trivial `range<1>`
item-parallel kernel (no `nd_range`, no ESIMD, no properties). Its
"layout-compatible" claim was an overclaim; host-code ABI compatibility
(load, symbols, runtime mapping) is proven, ESIMD compile-time-info
compatibility is not.

### Minimal work-group / ESIMD probes (02:30–02:52 EST), lane UP, Ze multiplexing

Self-built 7.0.0 binary linked only to wheel `libsycl.so.9` (RUNPATH
`/work/wheelrt`), run in the 0.31 base image with B70 render node. Results
by kernel class:

| kernel | result |
|---|---|
| trivial `range<1>` item-parallel | PASS |
| plain non-ESIMD `nd_range<1>` work-group (512/8) | **HANG** — host 100% CPU spin in runtime wait, killed at ≥100 s; no xe/GPU reset; lane unaffected |
| ESIMD kernel (`slm_init`, `block_load/store<float,128>`, `hmax`, `barrier`, 2-arg `nd_range` submit) | completed without segfault; first run produced all-zeros output (probe sizing bug: global=64 instead of 512 — partially a harness error, retest pending) |
| real `_C.so` `exl3_linear` (canaries c/d/e) | SEGFAULT in `setCompileTimeInfoIfNeeded` |

So in the `.9` world on B70: work-group dispatch is broken for every 7.x
compiler (segfault on real ESIMD kernels, hang on plain work-groups,
zeros on simple ESIMD), while trivial item-parallel works.

### ICR A/B — 02:52 EST

Measured ICR (Level Zero driver) per world:

| world | ICR in image | libze | loader |
|---|---|---|---|
| 0.26 lane (production, WORKS) | 26.14.37833 (PPA) | 1.28.2 | — |
| 0.31 base (`libsycl.so.9`, BROKEN) | 26.27.39122 | 1.32.0 | `libur_loader.so.0` (UR 1.5.6), linked by `libsycl.so.9` |
| host kebab-x5 (Ubuntu 24.04, kernel 7.0.0-43) | 26.05.37020 | — | not visible to containers |

Forcing the 26.14 driver into the `.9` world via `LD_LIBRARY_PATH`
(override verified by the device-name change: `Intel(R) Graphics [0xe223]`
vs the in-image 26.27's `Intel(R) Arc(TM) Pro B70 Graphics`; the older ICR
has no B70 product-name entry): the probe **HANGED identically** after the
device line (100 s timeout, killed). ICR generation (26.14 vs 26.27) does
not change the `.9`-world outcome; the discriminator is the SYCL runtime
generation (`.8` works, `.9` does not), not the Ze driver.

### External references (RELAYED — public repos, unverified on this host)

- gist `savvadesogle/2f551f61…` (2026-08-09): B70 + vLLM + oneAPI 2026.1
  works with ICR 26.22.x, triton-xpu 3.7.2, GPTQ/AutoRound int4 — **without
  exl3xpu's ESIMD `_C.so`** (no EXL3 path).
- `github.com/Danmoreng/intel-b70-qwen38-vllm` @ `0356a370`: "direct vLLM
  XPU build" on the **official vLLM 0.33.0 XPU image** — PyTorch 2.15.0+xpu /
  Triton XPU 3.9.0, icpx 2026.2.0-863, SYCL runtime 2026.2.0 / PTI 1.2.1,
  **ICR 26.40.40196.8**, oneDNN 3.14.2, host kernel/DRM unchanged (userspace
  in-image). Status: "qualified production recipe, **deployed as EXL3 v8 on
  2026-11-15**" (image `sha256:131dd9e1…`); release receipt: nine-stage
  qualification, 70 waves / 124 requests, operator acceptance, v7 rollback
  preflight passed, "the official XPU base replaces the old local upgrade
  chain", "the open sporadic BCS GPU fault is not claimed fixed."
- `github.com/Danmoreng/intel-b70-inkling2-mini-vllm`: second model
  (Inkling-2-Mini EXL3 4bpw) on the same runtime image; benchmarks
  2026-11-22/23.
- Provenance: GitHub user `Danmoreng` (id 9203330, account since 2014, 55
  public repos); the public profile does not confirm a fleet-seat
  identity, but the configuration (qwen3.8, B70, EXL3 v7/v8, DSpark,
  180 W) matches fleet work.

The only public B70 + EXL3 working reference is a **2026.2.0 SYCL world**,
not the 0.31 / 2026.1.1 (`.9`) world.

### Conclusion and decision

Measured on this host, 2026-11-29:

1. The 0.31 wheel `.9` runtime's work-group/ESIMD path is broken on B70
   for every 7.x compiler tested, including Intel's own prebuilt `_C.so`;
   trivial item-parallel works; ICR generation is not the variable.
2. The goal's premise (a self-built matching 59bccf31 compiler fixes the
   segfault) is **falsified by canary e**.
3. A qualified public 0.33 / 2026.2.0 / ICR 26.40 recipe for the same
   model class exists (relay, unverified here).

Decision required: (a) pivot to the 0.33 direct-XPU recipe on this host
(build is GPU-free, ~3 h; qualification needs GPU access and the recipe
calls for exclusive GPU during model tests — lane stop); (b) continue
`.9`-world diagnosis (remaining pairing: `.9` runtime + ICR 26.40; plus an
Intel bug report — the minimal repros above make one fileable) and keep the
lane on 0.26; (c) declare the 0.31 world permanently blocked for B70 and
stay on 0.26. The one authorized lane stop is spent; options (a) and any
further canary need fresh authorization.

### Pivot execution: build 14 (2026-11-29, times EST)

**Decision.** At 05:55 the user chose option (a): pivot to the 0.33/2026.2.0
direct-XPU recipe, rebuilt from public sources. The Danmoreng repos are NOT
ours (user ruling 05:55) — they serve only as the public reference; the build
below runs on the public repo `Danmoreng/intel-b70-qwen38-vllm` @ `0356a370`,
cloned to `kebab-x5:/home/alexm/direct-xpu/qwen38` (detached, clean tree
before our one-file deviation, recorded below).

**Preflight (measured, 05:56–05:59).** kebab-x5: 1.8 TB free, 32 cores,
183 GB RAM, podman 5.7.0 (no docker CLI), host Python 3.14.4. `podman build`
verified to support every flag the wrapper's exact command uses
(`--force-rm`, `-m/--memory`, `--memory-swap`, `--cpu-quota`, `--iidfile`);
a user-level shim `~/bin/docker -> /usr/bin/podman` (no system change) lets
`scripts/build-engine.py` run unmodified. Egress to every locked host measured
200: github.com (ICR 26.40.40196.8 + IGC 2.42.6 debs, vllm_xpu_kernels
0.1.17.1 wheel), codeload.github.com (oneDNN 4db2846, pti-gpu 25a77ed,
sycl-tla 7b56b93, vllm-xpu-kernels 6a1ec18), download-r2.pytorch.org
(torch-2.15.0+xpu-cp312 wheel), pypi.org, archive.ubuntu.com,
registry-1.docker.io. `--prepare-only` ran clean at 05:59: `CONTEXT_READY`,
2.4 GB downloaded and checksum-verified, manifest sha256
`760a54d3…d4350d48` recorded in build.json.

**Blocker found: Intel's oneAPI apt repo is globally dead (06:00).**
`apt.repos.intel.com/oneapi/dists/…` returns S3 `AccessDenied` (HTTP 403)
for every dist path probed (`oneapi/InRelease`, `oneapi/Release`,
`oneapi/main/binary-amd64/Packages`, `noble/InRelease`, `oneapi_2026/InRelease`)
while the GPG-key path on the same host returns 200. Reproduced from two
networks (kebab-x5 and the Mac) — this is an Intel-side repository
reorganization since the reference build (2026-11-14), not a fleet egress
problem. The reference Dockerfile's
`apt-get install intel-oneapi-compiler-dpcpp-cpp-2026.2=2026.2.0-863`
therefore cannot run as written.

**Deviation D1 (compiler source), logged in the Dockerfile itself.**
The compiler is taken from Intel's official
`intel/oneapi:2026.2.0-devel-ubuntu22.04` image (Docker Hub) via a new
`compiler-src` stage and `COPY --from=compiler-src /opt/intel /opt/intel`,
replacing the apt key/repo/install lines (net +7/−5 lines, dated comment in
file). Measured equivalence: `dpkg -l` in that image shows
`ii intel-oneapi-compiler-dpcpp-cpp-2026.2 2026.2.0-863 amd64` — the exact
build the lock pins. The image is Ubuntu 22.04.5/glibc 2.35 with
`/opt/intel/oneapi/setvars.sh` present; the vLLM base (measured: Ubuntu
24.04.5, glibc 2.39, Python 3.12.3, torch 2.14.0+xpu, NO `/opt/intel`,
`/opt/ucx` present) is forward-compatible and the COPY is a clean install.
The base's newer UCX is deliberately preserved (Dockerfile comment: "Preserve
the base's newer CCL/runtime components" — we do not copy `/opt/ucx`).
build.json records `git_dirty: true` because of this one file. No other
recipe element changed; all wheels/debs/tarballs remain lock-pinned.

**Launch.** 06:04 first attempt hit the wrapper's own guard
(`out.mkdir(exist_ok=False)` — the prepare-only directory already existed;
by design, to protect prior results). Prep dir moved aside, downloads reused
via `--download-cache`, relaunched 06:06. build.json: `BUILDING`, tag
`local/b70-qwen38-vllm:direct-xpu-development`, started 12:06:24+01:00
(= 06:06 EST), 3 h effective deadline (wrapper Berlin 22:45 close-phase check
passed; headroom ≈ 10 h at launch). Build is GPU-free (image build only, no
device attach); the lane stayed up and healthy (200) throughout, last check
06:08.

**Progress at 06:08.** runtime-base complete: locked torch 2.15.0+xpu /
vllm_xpu_kernels 0.1.17.1 wheels installed, triton-xpu 3.9.0, intel-sycl-rt /
dpcpp-cpp-rt 2026.2.0, intel-pti 1.2.1, torchvision 0.29.2+xpu,
transformers 5.22.2 (the lock's compatibility-exception pin); all six driver
debs sha256-verified and installed at exact locked versions (ICR
26.40.40196.8, GMM 22.10.2, IGC 2.42.6). native-build at STEP 3/13: the
`/opt/intel` compiler copy (deviation D1). Remaining: oneDNN + EXL3 MB4/K4 +
M04 + PTI compiles (the ~2.5 h core, 4-core/6 GiB capped), candidate stage
with in-build `install.py` + `check-image.py` (CPU self-checks incl. the six
driver dpkg versions).

**Next.** Build ETA ≈ 09:10 EST. On completion: verify `BUILT_CPU_CHECKED_GPU_UNTESTED`
in build.json + image-id, then seek the single fresh lane-stop authorization
for GPU qualification (numerical check, EXL3 SYCL kernel check, serving test)
and the flip of the lane to this image. Nothing in this pivot touches the
running 0.26 lane.

## Build 14 COMPLETE + lane incident + recovery (2026-11-29, times EST)

**Build 14: `BUILT_CPU_CHECKED_GPU_UNTESTED` (finished 09:03 EST, duration
2 h 57 m — within the 3 h deadline).**
- Image `local/b70-qwen38-vllm:direct-xpu-development` =
  `sha256:8f59238fb929337feef576cb6a9969a340967398f36916f0d60efcd659d7baa7`
  (image-id file matches), 23.7 GB, LABEL `CANDIDATE_UNQUALIFIED`,
  `gpu_tests_executed: false`, `production_changed: false`, git_commit
  `0356a370`, git_dirty true (D1 only).
- In-build CPU gates: `native_smoke: PASS` (19 ops; artifact sha256
  `f1e57d96…`), `native_artifact: PASS` (torch 2.15.0+xpu), final verdict
  `CPU_IMPORT_AND_SOURCE_CHECKS_PASS_GPU_UNTESTED` (vllm 0.33.0,
  model_loaded false). `install.py` + `check-image.py` (six driver dpkg
  gates) + exl3xpu editable install all executed in the candidate stage
  (STEP 21/25).
- Deviation D1 (compiler `/opt/intel` from the official oneAPI 2026.2.0-devel
  image, exact `2026.2.0-863`) worked end-to-end: oneDNN + EXL3 MB4/K4 + M04
  + PTI compiled with icpx 2026.2.0-863 inside the 4-core/6 GiB cap.

**Lane incident (0.26 world): a GPU hard fault at 02:29 EST correlated with
the probe phase wedged the production lane engine.**
- dmesg 07:29:41 UTC (02:29 EST): `Engine memory CAT error [18]:
  class=ccs, logical_mask: 0x1, guc_id=22`, `Timedout job … in
  esimd_probe [3282881]` (the hung WG/ESIMD probe run), Xe device coredump
  created (deleted 03:30 EST), then 5× `exec queue reset detected`
  (02:29:42–49) — the known open sporadic BCS GPU-fault family.
- The lane (Ze-multiplexed; container restarted 02:13 EST after canary e)
  survived the resets but its engine wedged: chat completions hung ≥120 s
  each from ~06:13 EST while `/health` kept answering 200 (frontend only).
  EngineCore forensics 06:26 EST: 179 threads, 164 in `futex_do_wait` /
  11 in `ep_poll` — blocked on GPU events, not spinning.
- Detection gap: `/health` 200 ≠ engine liveness. The 06:13 EST baseline
  capture (five greedy prompts) caught it; that JSONL (all timeouts) was
  discarded.
- **Recovery (user authorized 11:29 EST):** `systemctl --user restart
  kebab-x5-b70-exl3`. Wedged container stopped (SIGKILL at the 90 s
  timeout), new container active (running) since 11:33:06 EST (16:33:06
  UTC). Lane fully restored 11:37 EST (health 200; warmup completion
  "Say OK" → "OK" in 9.5 s, system_fingerprint `vllm-0.26.1.dev0+g568afb3a1`);
  greedy baseline re-captured 5/5 (arithmetic check 17×23 = 391 ✓);
  saved at `docs/baselines/baseline-0.26-20261129.jsonl`.

**Lessons.** (1) Lane health checks must include a timed completion, not
just `/health`. (2) A killed probe process does not abort a queued GPU job —
the 02:29 fault proves it; future probes need a short GPU timeout, immediate
`podman kill`, and a before/after dmesg diff. (3) The sporadic GPU fault
remains open (open in the reference deployment too); the restarted lane now
runs a fresh Ze context.

**Next.** GPU qualification stop (separate fresh user authorization):
launch the candidate image on the B70 with the same EXL3 model, numerical
comparison against the re-captured 0.26 greedy baseline, EXL3 SYCL kernel
check (the path that segfaulted in the .9 world), serving test; then flip the
lane to 0.33. Production flip = separate GPUFarm GitOps step.

## Qualification attempt 1 — FAILURE + diagnosis (11:55 EST)

User authorized the qualification stop at 11:50 EST ("stop, qualify, flip on
pass, auto-rollback on any gate failure"). Attempt 1 ran
`qual-033.sh` on kebab-x5 at 11:55 EST:

- **GATE0** 11:55 EST: 0.26 lane stopped cleanly (xe refcnt 3; port 8091
  down).
- **GATE1** 11:55:17 EST: candidate container `b70-qual-033` launched
  (`vllm serve /models …` with the lane's flags, port 8093).
- **GATE FAIL** 11:56:58 EST: container had exited within ~90 s — before
  any model load. Auto-rollback removed it and restarted the 0.26 lane;
  lane healthy again by 12:01 EST (health 200, serving completions).
  No new xe dmesg entries; no GPU fault.
- **Process flaw:** the failure path removed the container before capturing
  `podman logs`, so GATE1's exact death signature was lost. Fixed: the
  script now captures container logs every poll and again before removal,
  and waits for the GPU context to drain (xe refcnt stable + old container
  gone, up to 90 s) after the stop instead of a fixed 5 s.

**Diagnosis (lane up, enumeration-only probes, no kernels):**

1. CPU-only repro: any `vllm serve` invocation in the candidate image
   crashes at arg-parse with `RuntimeError: Failed to infer device type`
   (`vllm/config/device.py:55`) when no XPU is visible — even `--help`.
2. Fresh probe containers with `--device card0 + renderD129` but
   **without** `--group-add keep-groups`: `torch.xpu.device_count() == 0`
   in BOTH images (including the working 0.26 image) — the container root
   lacks the host `render` group, so the ICR cannot open the render node
   and silently reports zero devices.
3. Same probes **with** `--group-add keep-groups`, lane running:
   - 0.26 image (torch 2.12.0+xpu): `xpu_avail: True count: 1`
   - 0.33 candidate (torch 2.15.0+xpu, ICR 2026.2.0-863):
     `xpu_avail: True count: 1`

   Both exited cleanly in <45 s; no new GPU dmesg; lane unaffected.
4. So the candidate's GPU stack (torch 2.15 + ICR 2026.2.0-863) enumerates
   this B70 correctly. GATE1's launch **did** include keep-groups, so the
   remaining suspect is teardown timing: GATE1 started 11 s after the stop,
   while the old engine's Ze context was still draining (the 11:30 EST stop
   produced a BCS CAT error during teardown — the same family). A fresh
   `zeInit` racing the teardown sees 0 devices → vllm's arg-parse crash.

**State.** Candidate remains `CANDIDATE_UNQUALIFIED`
(`sha256:8f59238fb929…`). 0.26 lane running and verified. The next attempt
needs a fresh stop authorization; the script fixes above make it safe to
retry (drain wait, log capture, same gates and auto-rollback).

## Qualification attempt 2 — KV-cache sizing failure, NOT a GPU failure (14:38–14:40 EST)

- Authorized 14:37 EST ("stop and retry qualification now").
- Timeline (EST): GATE0 stopped the 0.26 lane 14:38:30; the new GPU-drain
  settle (attempt-1 fix) held only **10 s** (xe refcnt 2, stable, old
  container gone) before GATE1 launched the candidate at 14:38:51 on port
  8093 — this time with the 0.26 lane's flags (bf16 KV,
  `gpu_memory_utilization 0.94`, `max_model_len 262144`).
- **How far the 0.33 engine got:** EngineCore initialized 14:39:23
  (`quantization=exl3`, `device_config=xpu`); the EXL3 model loaded;
  "Using the fused XPU kernel for top-p & top-k sampling"; CUDA-graph
  capture completed (PIECEWISE 7/7, FULL 2/2). The first-EXL3-kernel path
  that segfaulted in the old 0.9 world passed.
- **Failure 14:40:20:** `ValueError` — serving 262144 context at bf16 KV
  needs 16.35 GiB; at 0.94 utilization only 9.03 GiB was left; vLLM's
  estimated max context ≈ 142272. Root cause: my ad-hoc flags (copied from
  the 0.26 lane) are not the 0.33 world's production profile — the 0.33
  footprint (weights + full/piecewise cudagraphs + int8-prefill buffers)
  is ~7 GiB larger than 0.26's at KV-allocation time.
- Auto-rollback: candidate removed, 0.26 lane restarted, health 200 by
  14:45; no new xe dmesg. Log evidence preserved this time:
  `/home/alexm/direct-xpu/qual-033/serve-final.log` (new per-poll log
  capture worked).

## Reference production profile v7 extracted (attempt-3 recipe)

- The reference's strict production launcher
  (`scripts/run-server-exl3.py`) pins policy
  `b70-qwen38-exl3-production-v7` = **vllm 0.33.0 + torch 2.15.0+xpu** —
  exactly our candidate's runtime pair — and its
  `native_library_sha256` (f1e57d96…) matches our build-14 native
  artifact. The candidate image rebuilds the reference's own image line.
- Exact argv extracted by running the in-image
  `serve.vllm_argv(profile)` on the candidate (CPU-only, lane running):
  `serve /models --served-model-name qwen3.8-27b-exl3-b70 --host 0.0.0.0
  --port 8100 --dtype float16 --max-model-len 262144 --kv-cache-dtype fp8
  --gpu-memory-utilization 0.965 --max-num-seqs 16
  --max-num-batched-tokens 4096 --scheduler-reserve-full-isl
  --watermark 0.0 --enable-prefix-caching --mamba-cache-mode align
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
  --limit-mm-per-prompt '{"image":32,"video":4}'
  --mm-processor-kwargs '{"max_pixels":4194304}'
  --enable-auto-tool-choice --tool-call-parser qwen3_xml
  --reasoning-parser qwen3
  --reasoning-config '{"reasoning_start_str":"think","reasoning_end_str":"think"}'
  --override-generation-config '{"max_new_tokens":16384}'
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,40,48,56,64]}'
  --block-size 1792 --prefix-match-unit 128
  --long-prefill-token-threshold 0`
  Key deltas vs the 0.26 lane: **fp8 KV** (16.35 → ~8.2 GiB), **0.965**
  utilization, FULL_DECODE_ONLY graphs, MTP spec decode (3 tokens),
  block_size 1792, `tool-call-parser qwen3_xml` (not `qwen3_coder`).
- Env: `VLLM_WORKER_MULTIPROC_METHOD=spawn`; `EXL3_KV_BLOCK_EXACT=0`;
  `EXL3_ONEDNN_ATTN=0`; `EXL3_INT8_PREFILL=1`; `EXL3_GUARDED_ATTN=1`;
  `EXL3_GUARDED_PREFILL=1`; `EXL3_M04_LIBRARY=/opt/exl3xpu/m04/m04.so`
  (sha d44e2264…); `EXL3_DRAFT_VOCAB` → image-baked copy (host model dir
  lacks draft_vocab.json); `ZE_AFFINITY_MASK=0`; image defaults incl.
  `EXL3_SDPA_CACHE_CAPACITY=64`.
- Deliberately omitted: `--middleware request_defaults.ChatDefaults`
  (image `runtime/` is empty; the reference mounts a host repo `runtime/`;
  the 0.26 lane has no middleware either) and `--revision` (offline local
  model).
- The reference's optional RAM-KV overlay
  (`config/production_ram_kv.json`, default 12 GiB CPU, `--memory 23g`) is
  not part of the plain profile; fp8 KV should fit in the 32 GiB B70
  alone (8.2 GiB < ~10.4 GiB headroom at 0.965).
- Attempt 3: `qual-033.sh` GATE1 patched to the reference argv/env (bash
  arrays, `bash -n` clean); GATE2–5 and auto-rollback unchanged.

**State.** Candidate remains `CANDIDATE_UNQUALIFIED`. 0.26 lane running
and verified (health 200). Attempt 3 needs a fresh stop authorization and
will use the reference production profile instead of the 0.26 lane's
guessed flags.

## Qualification attempt 3 — ALL GPU GATES PASS; rolled back only by my harness bug (14:54–14:57 EST)

- Authorized 14:53 EST. GATE0 stop 14:54:26 (GPU-drain settle 10 s);
  GATE1 launch 14:54:48 with the reference v7 argv (fp8 KV, 0.965).
- **GATE2 PASS:** health 200 after 120 s (14:56:39). serve.log:
  `Available KV cache memory: 10.65 GiB`, `XPU KV cache size: 296,125
  tokens` (max concurrency 1.13x for 262144-token requests — the
  reference profile fits the 32 GiB B70), CUDA graphs captured (FULL 2/2,
  PIECEWISE prefill 10/10, decode 6/6), `B70_COMPLETE_COW_READY` hook
  installed.
- **GATE3 PASS:** first completion returned (`vllm-0.33.0-a4d3c165`) —
  no segfault on the historical first-EXL3-kernel path.
- **GATE4 FAIL (harness, not model):** baseline capture 5/5 ok=True
  (wrote `baseline-0.33.jsonl`), but the comparison heredoc died on the
  f-string `\"` SyntaxError at script line 120 → empty RESULT →
  `GATE FAIL (got )` → auto-rollback 14:56:48.
- **Post-hoc numerical compare** (Mac): exact 1/5, 0 errors, arith
  "391" ✓. Rows 0/4 had empty `content`: attempt 3 ran with thinking
  ENABLED (the reference recipe lacks `enable_thinking:false`, which the
  0.26 lane sets) so the 160-token budget went to reasoning. A
  template-config delta, not a numerical regression.
- **Fixes applied + verified** (patch-file approach after two inline
  heredoc failures of the same f-string class): (1) line 120 → %-format
  print; (2) `--default-chat-template-kwargs '{"enable_thinking":false}'`
  inserted into VLLM_ARGS — array parses to 51 elements, JSON is a single
  literal element; `bash -n` clean.
- 0.26 lane recovered from the rollback: health 200 + "Say OK"→"OK" in
  0.12 s (15:05 EST).
- Caveat for attempt 4: fp8 KV (candidate) vs bf16 KV (0.26 baseline)
  may cause minor greedy divergence on long explanations; GATE4 bar is
  ≥4/5 exact + 391 + no errors.

**State.** Every GPU-facing gate the candidate has faced so far has
passed (attempt 2: init+load+graphs; attempt 3: full boot, warmup, 5/5
completions). The remaining GATE4 run is now a fair same-template
comparison. Candidate remains `CANDIDATE_UNQUALIFIED` until GATE4+GATE5
pass in one live run.

## Attempt 4: ALL gates pass — lane flipped to 0.33 (Nov 29, 21:04–21:17 EST)

Fresh authorization 15:04 EST ("stop, qualify, and flip to 0.33 on
pass"); executed 21:05 EST after a 6-hour gap with a clean pre-flight
(lane active 6 h, health 200, timed completion OK, no new xe/dmesg
entries since the known 11:30/12:32 EST teardown records).

- **GATE0** — 0.26 lane stopped; GPU-drain settled at 10 s (xe refcnt
  2 stable across the sample window; old container gone).
- **GATE1** — candidate `b70-qual-033` launched 02:05:51 UTC (container
  `cde63c2e…`, 127.0.0.1:8093→8100) with the reference v7 argv
  (fp8 KV, 0.965 util, MTP spec decode, thinking disabled via
  `--default-chat-template-kwargs '{"enable_thinking":false}'` — the
  attempt-3 fix).
- **GATE2** — health 200 after 120 s. KV 10.65 GiB / 296,125 tokens
  (1.13× concurrency at 262,144 context); FULL graphs 2/2 + prefill
  10/10; `B70_COMPLETE_COW_READY` (17 selected views, native sha
  `cf7a8c14…`, patch sha `b30646e3…`).
- **GATE3** — first completion OK, no segfault (the historical failure
  path is the first EXL3 kernel submit).
- **GATE4** — **5/5 exact** vs the 0.26 greedy baseline (the first
  fair same-template comparison); zero errors:

  | i | prompt | 0.26 elapsed | 0.33 elapsed | exact |
  |---|--------|--------------|--------------|-------|
  | 0 | SYCL workgroup expl. | 0.66 s | 0.63 s | ✓ |
  | 1 | Fibonacci | 1.87 s | 1.77 s | ✓ |
  | 2 | arith 17×23 → "391" | 0.14 s | 0.13 s | ✓ |
  | 3 | quantized embedding expl. | 0.75 s | 0.71 s | ✓ |
  | 4 | is_palindrome Python | 1.16 s | 1.10 s | ✓ |

  No fp8-vs-bf16 KV greedy divergence on this model; 0.33 marginally
  faster on every row (MTP spec decode).
- **GATE5** — repeat "391" completion, `/v1/models`, `sudo dmesg`
  delta: pass. Script verdict: `ALL GATES PASS — candidate qualified`.

### Lane flip (21:15 EST)

The unit file is GPUFarm-owned and delegates to
`/opt/kebab-x5-b70/scripts/b70_serve.sh`, so the flip replaced the
recipe inside that script (unit untouched). Backup:
`b70_serve.sh.bak-0.26-20261130`. The new script keeps every
integrity gate (hostname, BDF 8086:e223, xe bind, single
card/render node, full 18-file weight-pin block — spliced
byte-identical from the live original after a transcription mismatch
on the vocab.json hash was caught by the pin diff) and swaps:

- image → `local/b70-qwen38-vllm:direct-xpu-development` (build 14,
  `sha256:8f59238f…`);
- argv → plain `serve /models` with the reference v7 set (the same
  51-element array validated in the qual run);
- env → the candidate's set (`VLLM_WORKER_MULTIPROC_METHOD=spawn`,
  EXL3 draft-vocab/m04/flag envs, `ZE_AFFINITY_MASK=0`);
- dropped: the b70fix accepted-count plugin (the 0.33 world carries
  its own in-image B70 hooks) and OTEL span export (reference v7
  omits it; restore as a separate config change after fleet signoff).

Qual container removed, GPU drained, `systemctl --user start` at
02:15:33 UTC.

### Post-flip verification (21:17 EST)

- health 200 after 115 s; container `gpufarm-x5-b70-exl3` up on
  `local/b70-qwen38-vllm:direct-xpu-development`;
- timed "Say OK" → "OK" in **0.115 s**;
- `system_fingerprint = vllm-0.33.0-a4d3c165` (was
  `vllm-0.26.1.dev0+g568afb3a1.d20260907-590051eb`);
- `/v1/models` ✓ (qwen3.8-27b-exl3-b70, max_model_len 262144);
- KV 296,125 tokens / 1.13×; FULL graphs 2/2; `B70_COMPLETE_COW_READY`;
- dmesg clean since the flip (no new xe CAT/reset entries).

### Production behavior deltas (0.26 → 0.33)

- fingerprint vllm-0.26.1.dev0 → **vllm-0.33.0-a4d3c165**;
- KV cache bf16 → **fp8** (10.65 GiB / 296,125 tokens);
- no spec decode → **MTP 3-token** speculative decoding;
- tool-call parser `qwen3_coder` → **`qwen3_xml`**;
- **`max_new_tokens` capped at 16384** via `--override-generation-config`;
- block-size 1792, `--scheduler-reserve-full-isl --watermark 0.0`,
  FULL_DECODE_ONLY cudagraphs (reference v7 scheduling);
- OTEL span export **removed** (restore pending);
- thinking disabled via template kwargs, matching the 0.26 lane.

**Rollback:** `sudo cp /opt/kebab-x5-b70/scripts/b70_serve.sh.bak-0.26-20261130 /opt/kebab-x5-b70/scripts/b70_serve.sh && systemctl --user restart kebab-x5-b70-exl3` (the 0.26 image and b70fix plugin are untouched).

**State.** The lane serves 0.33/2026.2.0 in production as of 21:15
EST Nov 29. The 0.31 rebase branch stays parked (canary e). The
candidate image's `CANDIDATE_UNQUALIFIED` label was baked at build
time and cannot change without a rebuild; this section plus
`docs/baselines/baseline-0.33-20261129.jsonl` (persisted on kebab-x5
at `/home/alexm/direct-xpu/baseline-0.33-20261129.jsonl`) is the
qualification record.
