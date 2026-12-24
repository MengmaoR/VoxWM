<div align="center">

<h1>VoxWM: A Self-Evolving Voxel World Model</h1>

<p>
  <a href="https://mengmaor.github.io/"><strong>Xingjian Tian</strong></a> &nbsp;·&nbsp;
  Zhehan Tan &nbsp;·&nbsp;
  Hongyi Chen &nbsp;·&nbsp;
  Guohuan Xie &nbsp;·&nbsp;
  Haoqin Zhang &nbsp;·&nbsp;
  Xinhao Huang
</p>

<p><strong>Tsinghua University</strong></p>

<p>
  <a href="https://mengmaor.github.io/VoxWM/"><img src="https://img.shields.io/badge/Project-Page-0f172a?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.37697"><img src="https://img.shields.io/badge/arXiv-2612.37697-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.37697"><img src="https://img.shields.io/badge/HuggingFace-Daily%20Papers-1e293b?style=flat-square&logo=huggingface&logoColor=ffd21e" alt="HF Daily Papers"></a>
  <a href="https://mengmaor.github.io/VoxWM/#voxel-explorer"><img src="https://img.shields.io/badge/Live%20Demo-3D%20Voxel%20Explorer-1d4ed8?style=flat-square" alt="3D Voxel Explorer"></a>
</p>

<p><em>Explore without boundaries. Interact with lasting consequence. Watch worlds evolve on their own.</em></p>

<a href="https://mengmaor.github.io/VoxWM/#voxel-explorer">
  <img src="assets/readme/hero_teaser.webp" width="100%" alt="VoxWM autonomous 3D voxel world evolution">
</a>

<p><sub>
  Click above to inspect interactive 3D worlds directly in your browser via the <a href="https://mengmaor.github.io/VoxWM/#voxel-explorer"><strong>3D Voxel Explorer</strong></a>.
</sub></p>

</div>

---

## Overview

Interactive world models struggle to combine **unbounded spatial persistence**, **faithful live editing**, **autonomous off-screen dynamics**, and **drift-free observation** because video and coupled 3D-state pipelines entangle spatial memory, physics, and appearance inside bounded autoregressive rollouts.

**VoxWM** introduces a decoupled world-modeling paradigm centered on an unbounded, explicit **Global Voxel Map** (`16³` chunks, `K = 1,670` semantic voxel tokens) as the sole cross-module and cross-frame state interface. Deterministic external storage handles spatial addressing, persistence, and live user edits exactly, while three independent neural operators communicate strictly via discrete 3D voxel reads and writes:

| Module | Role | Core Mechanism | Structural Guarantee |
| :--- | :--- | :--- | :--- |
| **Global Voxel Map** | External world state | Unbounded `16³` chunk storage + frozen shared 3D Voxel VAE | Exact spatial addressing & lossless persistence |
| **VoxGen** | Spatial expansion | 26-neighbor conditioned latent Flow Matching DiT | Writes strictly to unoccupied coordinates; never overwrites persisted terrain |
| **VoxEvolve** | Autonomous dynamics | Dual-gated spatiotemporal Transformer on active `48³` (27-chunk) window | Advances off-screen fluid/solidification dynamics while preserving static geometry (`99.8%–99.9%`); departing chunks freeze losslessly |
| **Vox2Pix** | Observation rendering | Stateless single-frame (`T = 1`) voxel-conditioned PixelDiT | Zero RGB recurrence; eliminates long-horizon visual drift |

---

## Visual Highlights

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://mengmaor.github.io/VoxWM/#capabilities">
        <img src="assets/readme/physics_comparison.webp" width="100%" alt="Off-screen physics evolution and live edit persistence">
      </a>
      <br>
      <strong>Off-Screen Dynamics & Live Edit Persistence</strong>
      <br>
      <sub><code>100%</code> structural edit retention (<code>Edit IoU 0.999</code> vs. <code>&lt; 0.02</code>) and <code>3.4×–4.4×</code> off-screen Dynamic IoU while the camera explores elsewhere.</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://mengmaor.github.io/VoxWM/#capabilities">
        <img src="assets/readme/frontier_completion.webp" width="100%" alt="Neighbor-conditioned frontier 3D world expansion">
      </a>
      <br>
      <strong>Frontier 3D World Expansion</strong>
      <br>
      <sub>26-neighbor Flow Matching synthesizes coherent new terrain chunk-by-chunk (<code>5×–9×</code> lower Face-9 3D-FID) without altering persisted regions.</sub>
    </td>
  </tr>
</table>

<!-- Optional: drag launch_kit/02_x_launch_film_github_9mb.mp4 into GitHub's README editor below to embed the native full launch film player -->

---

## Key Results

Evaluated across **96 held-out closed-loop trajectories** (48 Track A 30 s loop-closure + 48 Track B 25 s dual-chunk editing & off-screen evolution) and dedicated component benchmarks against 5 video and coupled 3D world-model baselines:

<div align="center">
  <img src="assets/readme/benchmark_overview.png" width="96%" alt="VoxWM quantitative benchmark summary">
</div>

<br>

| Benchmark | Metric | VoxWM | Comparison vs. Baselines |
| :--- | :--- | :---: | :--- |
| **Track A · Loop Closure** (30 s) | Self-Revisit LPIPS ↓ / Collapse ↓ | **0.109** / **0.00%** | **−76% to −81%** LPIPS · `29.18 dB` PSNR |
| **Track B · Live Editing** (25 s) | Edit Retention ↑ / Edit IoU ↑ | **100%** / **0.999** | Baselines `< 0.02` Edit IoU (`94.2%` background preservation) |
| **Track B · Off-Screen Physics** | Dynamic IoU ↑ | **0.395** | **3.4×–4.4×** higher (`0.090–0.115`) |
| **VoxEvolve · Dynamics** (up to 190 steps) | Static Preservation ↑ | **99.8%–99.9%** | **6×–14×** Cum. F1 · **>10×** Changed-Node Acc |
| **VoxGen · 3D Expansion** (3,000 worlds) | Face-9 3D-FID ↓ | **10.90** | **5×–9×** lower (`59.84–100.99`) · `12/12` pairwise wins |
| **System Efficiency** | Total Params / Peak VRAM | **~786M** / **3.80 GB** | **~1/9** peak VRAM of coupled 3D baselines (`33.4–38.1 GB`) |

---

## Release Roadmap

- [x] Technical report on [arXiv (2612.37697)](https://arxiv.org/abs/2612.37697)
- [x] Project page & interactive browser [3D Voxel Explorer](https://mengmaor.github.io/VoxWM/#voxel-explorer)
- [x] Featured on [Hugging Face Daily Papers](https://huggingface.co/papers/2612.37697)
- [ ] Open-source inference pipeline (`Global Voxel Map`, `VoxGen`, `VoxEvolve`, `Vox2Pix`)
- [ ] Pretrained model weights on [Hugging Face](https://huggingface.co/MengmaoReine/VoxWM)
- [ ] Closed-loop evaluation suite (Track A & Track B benchmarks)

---

## Citation

If you find VoxWM useful in your research, please consider citing:

```bibtex
@misc{tian2026voxwmselfevolvingvoxelworld,
  title         = {VoxWM: A Self-Evolving Voxel World Model},
  author        = {Xingjian Tian and Zhehan Tan and Hongyi Chen and Guohuan Xie and Haoqin Zhang and Xinhao Huang},
  year          = {2026},
  eprint        = {2612.37697},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.37697}
}
```

---

<div align="center">
  <sub>For questions or research inquiries, contact <a href="mailto:tianxingjian0520@gmail.com">Xingjian Tian</a> (<a href="https://mengmaor.github.io/">Homepage</a>).</sub>
</div>
