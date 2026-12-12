# AutoencoderKL

![autoencoderkl](assets/logo.png)

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/lavinal712/AutoencoderKL)

## About The Project

There are many great scripts for training VAE on Github. However, some repositories are no longer actively maintained, while others have not been updated to support the latest version of PyTorch. Therefore, I decided to create this repository to provide a simple and easy-to-use script for training VAEs with PyTorch Lightning. The code is also designed to be easily reused in other projects, saving development time.

### Features

- Train and fine-tune a variety of [image and video autoencoders](./docs/SUPPORTED_MODELS.md), including those used in Stable Diffusion, FLUX, Qwen-Image, HunyuanImage, Wan, and CogVideoX.
- Train VQ-VAE and VQGAN models and experiment with different quantization methods, including Vector Quantization (VQ), Residual Vector Quantization (RVQ), Finite Scalar Quantization (FSQ), and Lookup-Free Quantization (LFQ).
- Integrate with Hugging Face Diffusers to load pretrained autoencoders and export fine-tuned models.
- Customize encoders, decoders, regularizers, loss functions, and evaluation metrics through a modular, configuration-driven design.
- Evaluate reconstruction quality using PSNR, SSIM, LPIPS, and rFID for images and video frames, and rFVD for video clips.
- Access practical [training recipes](configs/) and [guidance](#Guidance) for training and fine-tuning autoencoders.

## Visualization

Illustration by [OWolfのPredator](https://www.pixiv.net/artworks/105374225).

![Cirno reconstructions, pixel differences, and latent PCA for nine image autoencoders](assets/visualization.webp)

## Setup

```bash
git clone https://github.com/lavinal712/AutoencoderKL.git
cd AutoencoderKL

# Option 1: Conda
conda create -n autoencoderkl python=3.12 -y
conda activate autoencoderkl
pip install -r requirements.txt

# Option 2: uv
uv sync --python 3.12
source .venv/bin/activate
```

## Usage

AutoencoderKL uses YAML configuration files to define models, datasets, and training settings. You can start with one of the existing [configurations](./configs/) and customize it for your own experiments.

### Configuration

Each configuration file consists of three main sections.

| Section | Description |
|:---|:---|
| `model` | Defines the autoencoder architecture, training objectives, and evaluation metrics. |
| `data` | Specifies datasets, data preprocessing, and dataloader settings. |
| `lightning` | Configures the trainer, callbacks, and distributed training strategy. |

To configure a module, specify its class path in target and its initialization parameters in params. For example, the following configuration defines a loss module.

```yaml
loss_config:
  target: sgm.modules.autoencoding.losses.GeneralLPIPSWithDiscriminator
  params:
    perceptual_weight: 0.25
    disc_start: 50001
    disc_weight: 0.0
    pixel_loss: l2
```

### Model

The [`AutoencodingEngine`](./sgm/models/autoencoder.py) allows you to build custom autoencoders by independently configuring the following components.

| Configuration | Description |
|:---|:---|
| `encoder_config` | Defines the encoder architecture. |
| `decoder_config` | Defines the decoder architecture. |
| `regularizer_config` | Specifies the latent regularization or quantization method. |
| `loss_config` | Defines the training objectives. |
| `metrics_config` | Specifies the evaluation metrics. |

### Training

Before training, specify your dataset paths in the `data` section of the configuration file. For custom datasets, refer to the existing [data loaders](./sgm/data/).

To train a VAE from scratch on ImageNet using 4 GPUs, run the following command.

```bash
torchrun --nproc_per_node=4 main.py \
    --base configs/autoencoder_kl_32x32x4.yaml \
    --train \
    --logdir logs/autoencoder_kl_32x32x4 \
    --scale_lr False
```

To fine-tune a pretrained autoencoder, specify the following parameters under model.params.

| Parameter | Description |
|:---|:---|
| `ckpt_path` | Path to a pretrained checkpoint. |
| `pretrained_model_name_or_path` | Hugging Face model ID or local directory for Diffusers models. |
| `trainable_ae_params` | Regular expression patterns that select which autoencoder parameters to optimize. |

For example, see the fine-tuning configurations for [FLUX VAE](./configs/flux_ae.yaml) and [Stable Diffusion VAE](./configs/diffusers_autoencoder_kl.yaml).

### Evaluation

To evaluate the latest checkpoint from a training run, use the following command.

```bash
torchrun --nproc_per_node=4 main.py \
    --train False \
    --resume logs/autoencoder_kl_32x32x4
```

Evaluation metrics are computed and aggregated using TorchMetrics during validation and testing. PSNR and SSIM are enabled by default.

You can customize the evaluation metrics through `model.params.metrics_config`. See [Metrics](./docs/METRICS.md) for available metrics and configuration examples.

## Guidance

Here are some practical guidelines for training and fine-tuning autoencoders.

- **Learning Rate**. A learning rate of `1e-4` for training from scratch and `1e-5` for fine-tuning can serve as a starting point. Set `--scale_lr False` to prevent automatic learning rate scaling.
- **Adversarial Training**. Introduce adversarial loss once the autoencoder achieves reasonable reconstruction quality. Use `disc_start_iter` and `disc_start` to control when adversarial training begins, and `disc_ramp` to gradually increase the contribution of the generator's adversarial loss.
- **Perceptual Loss**. Adjust `perceptual_weight` to balance pixel-level reconstruction accuracy and perceptual quality.
- **Fine-tuning**. When fine-tuning a pretrained VAE, consider freezing the encoder and optimizing only the decoder to preserve the original latent representation.

## Acknowledgments

This project builds upon [Stability-AI/generative-models](https://github.com/Stability-AI/generative-models) and draws inspiration from the training configurations of [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion).

We also thank the authors and contributors of the following projects for sharing their code and research with the community.

- [huggingface/diffusers](https://github.com/huggingface/diffusers)
- [FoundationVision/LlamaGen](https://github.com/FoundationVision/LlamaGen)
- [kakaobrain/rq-vae-transformer](https://github.com/kakaobrain/rq-vae-transformer)
- [duchenzhuang/FSQ-pytorch](https://github.com/duchenzhuang/FSQ-pytorch)
- [lucidrains/vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch)
- [bytetriper/RAE](https://github.com/bytetriper/RAE)
- [hustvl/LightningDiT](https://github.com/hustvl/LightningDiT)
- [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity)
