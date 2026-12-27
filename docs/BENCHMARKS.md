# Benchmarks

## Image

We evaluated all 50,000 ImageNet validation images at resolution 256 with seed `42`.

| Autoencoder | Compression | rFID ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|:---|:---:|:---:|:---:|:---:|:---:|
| SD VAE (MSE) | 8 × 8 | 0.693 | 26.910 | 0.7598 | 0.1303 |
| SD VAE (EMA) | 8 × 8 | 0.594 | 26.261 | 0.7450 | 0.1345 |
| SDXL VAE | 8 × 8 | 0.666 | 27.376 | 0.7812 | 0.1218 |
| SD3 Medium VAE | 8 × 8 | 0.192 | 31.289 | 0.8842 | 0.0603 |
| FLUX.1 VAE | 8 × 8 | 0.166 | 32.872 | 0.9157 | 0.0447 |
| FLUX.2 VAE | 8 × 8 | 0.105 | 33.077 | 0.9239 | 0.0356 |
| Qwen-Image VAE | 4 × 8 × 8 | 1.443 | 32.193 | 0.8973 | 0.0543 |
| HunyuanImage 2.1 VAE | 32 × 32 | 3.763 | 28.624 | 0.8187 | 0.1408 |
| DC-AE (Sana) | 32 × 32 | 0.844 | 24.552 | 0.6787 | 0.1708 |
| VA-VAE | 16 × 16 | 0.279 | 27.706 | 0.7978 | 0.0975 |
| RAE (DINOv2) | 16 × 16 | 0.620 | 19.210 | 0.5036 | 0.2540 |

## Video

We evaluated one center clip from each of the 3,783 videos in UCF101 test split 1 at resolution 256 with seed `42`.

| Autoencoder | Compression | Frames | rFVD ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Wan 2.1 VAE | 4 × 8 × 8 | 17 | 3.509 | 35.882 | 0.9576 | 0.0447 |
| Wan 2.2 VAE | 4 × 16 × 16 | 17 | 5.922 | 36.208 | 0.9604 | 0.0437 |
| CogVideoX VAE | 4 × 8 × 8 | 17 | 6.653 | 36.164 | 0.9573 | 0.0543 |
| HunyuanVideo 1.5 VAE | 4 × 16 × 16 | 17 | 13.233 | 35.410 | 0.9524 | 0.0744 |
| LTX-2 Video VAE | 8 × 32 × 32 | 17 | 26.186 | 28.667 | 0.8875 | 0.1318 |
| MiniMax-H3 VAE | 4 × 16 × 16 | 22 | 14.576 | 32.885 | 0.9301 | 0.0902 |
