# vLLM 0.31 rebase: toolchain blocker (2026-11-28 → 2026-11-29)

The 0.31 re-pin (branch `vllm-0.31-rebase`) is **shelved, not abandoned**: the code
and build recipe are complete and verified as far as possible without a matching
toolchain, and the lane runs the proven 0.26 image, where mamba #50729 is already
active (barrier overlay), so there is no correctness gap.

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

## Build 13: matching source state identified — self-built toolchain (in progress)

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

## Unblock conditions (any one)

1. Intel ships a **2026.1.1-matching compiler** (toolkit image or headers
   identical to `intel_sycl_rt-2026.1.1`) — note: neither 2026.1.0 nor 2026.2.0
   qualifies (canaries c and d), or
2. a next **Intel XPU vLLM base** (later `llm-scaler-vllm` tag) ships a
   self-consistent icpx + headers + runtime triple in-image, or
3. the 2026.1.1 internal ABI turns out to be shimmable (evidence so far says
   no: two independent public header sets fail at the same in-runtime
   location), or
4. the self-built compiler from the matching source state (build 13,
   `59bccf31`, in progress) passes the differential submit gate.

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
