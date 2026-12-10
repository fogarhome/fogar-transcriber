# Pascal GPU compatibility

> ⚠️ **Last updated:** 2026-07-09  
> **Reference PR:** [#63](https://github.com/fogarhome/fogar-transcriber/pull/63)

---

## Summary

This project pins the NVIDIA toolkit to **CUDA 12.2**. Do not upgrade to CUDA 12.3 or later while **Pascal**-architecture GPUs are in use.

---

## Affected GPUs (Pascal architecture, compute capability 6.1)

| GPU | VRAM | Status |
|---|---|---|
| GTX 1060 | 3GB / 6GB | ✅ Supported |
| GTX 1050 Ti | 4GB | ✅ Supported |
| Tesla P4 | 8GB | ✅ Supported |
| Tesla P40 | 24GB | ✅ Supported |
| Tesla P100 | 12GB / 16GB | ✅ Supported |
| Quadro P4000 | 8GB | ✅ Supported |
| Quadro P5000 | 16GB | ✅ Supported |

---

## Why CUDA 12.2 and not 12.8

Starting with **CUDA 12.3**, NVIDIA introduced *forward compatibility* — the ability to run a binary built for a newer GPU architecture on an older GPU. This feature requires the physical GPU to have compute capability **≥9.0** (Ampere or newer).

Pascal GPUs (compute 6.1) **do not support** this feature, and when `ggml-cuda` tries to initialize with a 12.3+ toolkit, it fails with:

```
ggml_cuda_init: failed to initialize CUDA:
forward compatibility was attempted on non supported HW
```

**CUDA 12.2** is the last NVIDIA toolkit version with full, stable Pascal support.

---

## What happens if you upgrade CUDA

1. **Dependabot** is configured to ignore `nvidia/cuda` PRs, so it should not create extra work for you.
2. If you upgrade manually to 12.3+, the container will **start**, but Whisper will **not use the GPU** — it silently falls back to CPU.
3. The log will show the `forward compatibility` error and inference will be slow.

---

## How to check that the GPU is being used

```bash
# During a transcription, watch the GPU:
docker exec fogar-transcriber nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader

# Expected output (GPU active):
# 1424 MiB, 100 %

# Output when running on CPU (NOT what you want):
# 2 MiB, 0 %
```

---

## Why `CMAKE_CUDA_ARCHITECTURES=61` is used

The Dockerfile builds `ggml-cuda` with `-DCMAKE_CUDA_ARCHITECTURES=61`, where `61` = Pascal (GTX 1060).

If you want to support another GPU in the future, change this value:
- **60** = Fermi (old, not recommended)
- **61** = Pascal (GTX 10xx, Tesla P-series)
- **70** = Volta (Titan V, Tesla V100)
- **75** = Turing (GTX 16xx, RTX 20xx)
- **80** = Ampere (RTX 30xx, A100, H100)
- **86** = Ada Lovelace (RTX 40xx)

---

## If NVIDIA drops CUDA 12.2

If NVIDIA removes CUDA 12.2 from its official containers, the options would be:
1. Use CUDA 11.x (11.8 is the last version with full Pascal support)
2. Build ggml-cuda from source with a CUDA 11.x toolchain
3. Move to an Ampere or newer GPU

Check the [CUDA compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/) before any change.
