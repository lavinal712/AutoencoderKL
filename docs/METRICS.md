# Metrics

<table>
  <thead>
    <tr><th>Metric</th><th>Configuration</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>PSNR</td>
      <td>
        <pre><code>psnr:
  target: torchmetrics.image.PeakSignalNoiseRatio
  params:
    data_range: 1.0
    dim: [1, 2, 3]
    reduction: elementwise_mean</code></pre>
      </td>
    </tr>
    <tr>
      <td>SSIM</td>
      <td>
        <pre><code>ssim:
  target: torchmetrics.image.StructuralSimilarityIndexMeasure
  params:
    data_range: 1.0
    gaussian_kernel: true
    sigma: 1.5
    kernel_size: 11
    reduction: elementwise_mean</code></pre>
      </td>
    </tr>
    <tr>
      <td>LPIPS</td>
      <td>
        <pre><code># GeneralLPIPSWithDiscriminator provides test/metrics/lpips.
# Optional TorchMetrics configuration for images:
lpips:
  target: torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity
  params:
    net_type: vgg
    normalize: true</code></pre>
      </td>
    </tr>
    <tr>
      <td>Reconstruction FID (rFID)</td>
      <td>
        <pre><code>rfid:
  target: torchmetrics.image.fid.FrechetInceptionDistance
  params:
    feature: 2048
    normalize: true</code></pre>
      </td>
    </tr>
    <tr>
      <td>Reconstruction FVD (rFVD)</td>
      <td>
        <pre><code>rfvd:
  target: sgm.modules.autoencoding.metrics.fvd.FrechetVideoDistance
  params:
    normalize: true</code></pre>
      </td>
    </tr>
  </tbody>
</table>
