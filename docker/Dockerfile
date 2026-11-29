# exl3xpu: EXL3 inference on Intel Arc (Battlemage) via vLLM XPU.
#
# The 0.31 base ships 2026.1 SYCL runtimes only (libsycl.so.9 under /opt/venv/lib;
# its /opt/venv/include header tree is mixed — old sycl/ internal ABI + new
# unified-runtime/ refs — and cannot compile host code that binds to the 2026.1
# runtime). PyPI carries no DPC++ compiler package and apt.repos.intel.com no
# longer serves one, so a genuine compiler toolkit is carried in as a build stage
# and _C.so is linked against the wheel runtime's libsycl.so.9 — one SYCL host
# runtime per process (two libsycl majors each open their own Level Zero
# context, and the first kernel submit through the older one segfaults;
# kebab-x5 B70 canary a/b, 2026-11-27).
# Toolkit choice history: icpx 2026.1.0 (intel/oneapi:2026.1.0-devel) exported the
# same libsycl.so.9 SONAME and all host symbols the wheel 2026.1.1 runtime needs,
# yet segfaulted at the first exl3_linear submit inside the runtime's
# setCompileTimeInfoIfNeeded — internal struct-layout drift at the host<->runtime
# ABI boundary that symbol tables cannot see (canary c, 2026-11-28; see
# docs/vllm-0.31-toolchain-blocker.md). This stage uses intel/oneapi:2026.2.0-devel
# (icpx 2026.2.0, same libsycl.so.9 SONAME) as the next attempt.
# The 2025.3 tree (from the 0.26 base) stays in the image for 0.26-world builds.
FROM intel/llm-scaler-vllm:0.26.0-b2@sha256:52218ad85513ab6686d4c090c83c2bd8c5b02423c63aa4dabd41837fe641fe3b AS oneapi-compiler
FROM docker.io/intel/oneapi:2026.2.0-devel-ubuntu22.04 AS oneapi-2026
FROM intel/llm-scaler-vllm:0.31.0-b1-experimental@sha256:a397e04d66494637862b1927ee92ab4dd8b2f03f0dc9d359ec9536959a88e704
COPY --from=oneapi-compiler /opt/intel/oneapi /opt/intel/oneapi
COPY --from=oneapi-2026 /opt/intel/oneapi /opt/intel/oneapi-2026
WORKDIR /opt/exl3xpu
COPY pyproject.toml ./
COPY exl3xpu ./exl3xpu
COPY csrc ./csrc
COPY scripts ./scripts
COPY models ./models
COPY bench ./bench
COPY tests ./tests
RUN bash scripts/build_ext.sh && pip install --no-deps --no-build-isolation -e . \
  && python3 -c "from importlib.metadata import entry_points as e; assert any(x.name=='exl3xpu' for x in e(group='vllm.general_plugins'))"
# The vLLM mamba overlapping-state-copy race (vllm-project/vllm#50729, merged
# 2026-08-17 as a02cfcc) is in this base natively: vLLM 0.31.0+xpu.llmscaler
# ships mamba_utils.py with is_left_overlap (2 hits) + tl.debug_barrier (1 hit),
# verified in-image 2026-11-28. The 0.26-era build-time overlay that carried
# this fix (docker/patches/mamba-50729-barrier.patch, kept in-tree as
# historical record) was dropped with the re-pin. Evidence:
# docs/mamba-50729-evidence.md.
ENV MODELS_DIR=/models
ENTRYPOINT ["python3", "scripts/serve.py"]
CMD ["models/qwen3.8-27b-exl3-4.00bpw", "--gpu", "0"]
