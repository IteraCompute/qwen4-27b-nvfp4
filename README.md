<div align="center">

<p align="center">
  <a href="https://iteracompute.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-light.svg">
      <img alt="IteraCompute" src="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-light.svg" width="240">
    </picture>
  </a>
</p>

# Qwen4-27B NVFP4 — ModelOpt Preparation Toolkit

**Community NVIDIA Model Optimizer `NVFP4` preparation workflow for a prospective dense `Qwen4-27B` release by [IteraCompute](https://iteracompute.com/).**

[![CI](https://github.com/IteraCompute/qwen4-27b-nvfp4/actions/workflows/ci.yml/badge.svg)](https://github.com/IteraCompute/qwen4-27b-nvfp4/actions/workflows/ci.yml)
[![Shipped Qwen4-35B-A3B NVFP4](https://img.shields.io/badge/Live_Now-Qwen4--35B--A3B--NVFP4-087DFF?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)
[![Active Toolkit](https://img.shields.io/badge/Active_Multi--Model_Toolkit-qwen4--35b--a3b--quant-090D16?style=flat-square&logo=github)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](LICENSE)

</div>

---

> **Looking for ready-to-run Qwen4 NVFP4 & MXFP4 checkpoints today?**  
> Our production **Qwen4-35B-A3B** quantizations are **already live and public on Hugging Face**:
> - **[`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)** — `24.58 GiB` GPU weights (`-63.7%` vs BF16), `20.479 dB` SQNR, single 32 GB RTX 5090 ready
> - **[`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)** — `23.64 GiB` GPU weights (`-65.1%` vs BF16), `18.897 dB` SQNR, Blackwell + Hopper/Ampere Marlin + ROCm
> - **Active Multi-Model Quantization Toolkit (`27` public checkpoints):** [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) · [Hugging Face Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
>
> **Status of this repository (`qwen4-27b-nvfp4`):** Preparation template only for a prospective dense `Qwen4-27B` release. There are no `Qwen4-27B` model weights, benchmark results, or validated `Qwen4-27B` compatibility in this repository. This project is independent and unaffiliated with Qwen or NVIDIA.

## What Is Ready Here

- A reproducible wrapper around NVIDIA's official Model Optimizer PTQ example, with a pinned upstream commit, explicit source revision, dry-run mode, and run provenance.
- A CPU-only artifact preflight that checks NVFP4 metadata, packed weight headers, tokenizer files, and shard completeness, then generates SHA-256 checksums.
- CI, automatic issue assignment, and a pull request template.
- A [release checklist](docs/RELEASE.md) and a [Hugging Face model card template](templates/MODEL_CARD.md).

Model Optimizer supports NVFP4 export for several existing Qwen architectures. Dense `Qwen4-27B` support remains unverified until an official upstream release exists; see the [official support matrix](https://github.com/NVIDIA/Model-Optimizer/tree/2758c046fbe041c5a645b360c71c384e227a8308/examples/hf_ptq). NVFP4 inference requires compatible NVIDIA Blackwell hardware and engine support.

## Prepare a GPU Environment

The toolkit itself uses Python 3.11+ and the standard library. GPU quantization uses the dependencies of the pinned upstream checkout. Run the following in a Linux CUDA environment, after checking its PyTorch/CUDA requirements:

```bash
git clone https://github.com/IteraCompute/qwen4-27b-nvfp4.git
cd qwen4-27b-nvfp4
git clone https://github.com/NVIDIA/Model-Optimizer.git ../Model-Optimizer
git -C ../Model-Optimizer checkout 2758c046fbe041c5a645b360c71c384e227a8308
python -m pip install '../Model-Optimizer[hf]'
```

The pinned version is a starting point. If a future dense `Qwen4-27B` needs new upstream support, update the pin and review the wrapper in a PR before using it. No remote model code is enabled by this wrapper.

## Quantize After an Official Dense Release

Replace both placeholders with the confirmed official repository and its full 40-character commit SHA. These are placeholders, not a claim that a dense `Qwen4-27B` model exists:

```bash
python scripts/quantize.py \
  --model-id 'Qwen/REPLACE_WITH_OFFICIAL_MODEL_ID' \
  --revision 'REPLACE_WITH_40_CHARACTER_SOURCE_COMMIT' \
  --modelopt-dir ../Model-Optimizer \
  --output-dir artifacts/Qwen4-27B-NVFP4 \
  --dataset cnn_dailymail \
  --dry-run
```

Remove `--dry-run` to download the pinned source and run quantization. The initial recipe requests NVFP4 weights and activations, leaving the KV cache at its original precision (512 calibration samples, sequence length 2048, batch size 1). Review quantized layer coverage and calibration data against the actual architecture before a real run.

After GPU and quality evaluation, run:

```bash
python scripts/validate_artifact.py artifacts/Qwen4-27B-NVFP4
```

This is a structural preflight; it cannot establish numerical accuracy or inference compatibility. Follow [the release checklist](docs/RELEASE.md) before uploading to Hugging Face or creating a GitHub release.

## Development

```bash
python -m unittest discover -s tests -v
```

Contribute through a PR; `main` requires the `tests` CI check. Open an [issue](https://github.com/IteraCompute/qwen4-27b-nvfp4/issues) for architecture support, calibration, evaluation, or packaging work.

---

## 中文说明

本仓库为潜在稠密版 **`Qwen4-27B`** 提前准备的 NVIDIA Model Optimizer `NVFP4` 量化与校验工作流模板。当前不包含 `Qwen4-27B` 模型权重或评测数据；如需立即部署**已公开发布的 Qwen4 量化权重**，请直接前往：
- **[`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)**（单卡 32 GB RTX 5090 可部署，已通过全量结构校验与 `SHA256SUMS` 核验）
- 活跃多模型量化工具仓：**[`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant)**（支持 11 个模型家族、27 套公开量化权重）

## License

The toolkit code is [MIT licensed](LICENSE). Model weights, tokenizers, and calibration datasets keep their own upstream licenses.

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Organization](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)

</div>
