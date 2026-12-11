# Evidence: Tutorial 5 on a clean Ubuntu 24.04 container (Hugging Face Jobs, 2026-12-11)

Image `ubuntu:24.04` with nothing preinstalled; villa commit f182f60bde294c50583515b7a1e97e44386af848.

## Install

| Run | Hardware | Packages | Result |
|---|---|---|---|
| `uv build` of vc_object_store | cpu-upgrade (8 vCPU) | the list from the first version of the note (no `libssl-dev`) | failed: `Could NOT find OpenSSL (missing: OPENSSL_CRYPTO_LIBRARY OPENSSL_INCLUDE_DIR Crypto)`. volume-cartographer failed the same way |
| `uv build` of volume-cartographer | cpu-upgrade, 32 GB RAM | note list + `libssl-dev` | configure passed; compile killed after ~17 min (`OOMKilled`) with the default parallelism |
| `CMAKE_BUILD_PARALLEL_LEVEL=4 uv sync --extra models` | cpu-upgrade | note list + `libssl-dev` | EXIT 0 after 5,219 s; `import torch, vc_reader, vc` works (torch 2.12.1+cu130) |
| `uv sync --extra models --no-install-package volume-cartographer` | t4-medium (8 vCPU) | note list + `libssl-dev` | EXIT 0 after ~12 min; `torch.cuda.is_available()` True, Tesla T4 |

## Training and inference (t4-medium, Tesla T4 16 GB)

- Data: `hf://buckets/scrollprize/datasets/ink/phercparis4/w00_20231016151002`, mounted read-only.
- Config: the tutorial's `ink_tutorial.json` with `num_iterations` 2000 (tutorial: 20000), `save_every`/`val_every` 500, `dataloader_workers` 4.
- Training: 2000/2000 iterations in 59 min 52 s (1.80 s/it), peak GPU memory 13,691 MiB, checkpoints ckpt_000500 … ckpt_002000 (1.13 GB each). Final logged loss 0.4753.
- Inference: tutorial command with `--mask-path` on a 2048×2048 region at the segment centre (segment 32249×51380). 324 patches, EXIT 0 in about 3 min.
- Prediction over the region: uint8, max 234, mean 137.0. `prediction_preview.jpg` is that region downscaled to 360×360. After a tenth of the tutorial's iterations the prediction is not legible; this run checks that the pipeline runs end to end, not model quality.
