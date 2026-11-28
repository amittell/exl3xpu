# vLLM 0.31 rebase: toolchain blocker (2026-11-28)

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

Build 11's pre-flight ABI gate compared exported symbols of the toolkit
`libsycl.so.9` (2026.1.0) against the wheel's (2026.1.1): identical except one
wheel-only addition (`modifiable_command_graph::get_id`) — the gate passed.

### Canary c crash (2026-11-28, kebab-x5 B70)

`torch.compile` completed (24.73 s), then the first `exl3_linear` submission
segfaulted:

```
sycl::_V1::detail::DeviceKernelInfo::setCompileTimeInfoIfNeeded(CompileTimeKernelInfoTy const&)
sycl::_V1::detail::ProgramManager::getDeviceKernelInfo(...)
sycl::_V1::detail::type_erased_cgfo_ty::invoker<exl3_linear(...)...>::call(void const*, sycl::_V1::handler&)
sycl::_V1::detail::queue_impl::submit_impl(type_erased_cgfo_ty const&, bool, code_location const&, bool, _V1::SubmissionInfo const&)
sycl::_V1::queue::submit_with_event_impl(...) const
exl3_linear(at::Tensor, ...)
```

Interpretation: the 2026.1.0-compiled host code passes
`SubmissionInfo`/`type_erased_cgfo_ty`/compile-time-kernel-info objects across the
host↔runtime boundary, and their **internal struct layouts drifted between
2026.1.0 and 2026.1.1**. Exported-symbol comparison cannot detect layout drift;
the crash location (runtime kernel-info parsing at first ESIMD submit) is the
expected signature. The cross-release bet (2026.1.0 headers ↔ 2026.1.1 runtime)
is lost.

## Unblock conditions (any one)

1. Intel ships a **2026.1.1-matching compiler** (toolkit image or headers
   identical to `intel_sycl_rt-2026.1.1`), or
2. a next **Intel XPU vLLM base** (later `llm-scaler-vllm` tag) ships a
   self-consistent icpx + headers + runtime triple in-image, or
3. the 2026.1.1 internal ABI turns out to differ from 2026.1.0 only where we can
   shim it (evidence so far says no).

Recipe when unblocked: `docker/Dockerfile` already stages the 2026.1 toolkit via
`COPY --from=intel/oneapi:…`, and `scripts/build_ext.sh` mode 3 selects it
automatically (`/opt/intel/oneapi-2026` present → icpx 2026.1 + true headers +
wheel-runtime link + forced `EXL3_NO_DNNL` + fail-loud `NEEDED` check). Swap the
toolkit tag for the matching release, re-run the nm gate, build, and one canary.

## Performance note (applies when the rebase lands)

In the 0.31 world `_C.so` builds with `EXL3_NO_DNNL=1` (oneDNN would drag in a
second SYCL runtime). The 0.31 lane therefore runs the **non-fused** int8 prefill
GEMM and, because `exl3_sdpa`/`exl3_sdpa_len` are registered only under
`#ifdef EXL3_DNNL` (`csrc/exl3_ops.sycl:776-781`), the **FA2 prefill fallback**
for fp8-KV (`exl3xpu/fp8kv_prefill.py:31` guards with `hasattr`). Correctness is
unaffected; prefill throughput is expected to be lower than the 0.26 lane.
