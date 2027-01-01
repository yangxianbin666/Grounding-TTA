<div align="center">

# Grounding-TTA: Test-Time Adaptation for Visual Grounding with Adaptive Bi-Contextual Self-Consistency Learning

**Xianbin Yang**<sup>1,2,3</sup>, **Yifan Xu**<sup>4</sup>, **Linhui Xiao**<sup>2*</sup>, **Jianhao Huang**<sup>1,2,3</sup>, **Xiaoshan Yang**<sup>1,2,3*</sup>, **Changsheng Xu**<sup>1,2,3</sup>

<sup>1</sup>State Key Laboratory of Multimodal Artificial Intelligence Systems (MAIS), Institute of Automation, Chinese Academy of Sciences (CASIA)<br>
<sup>2</sup>Peng Cheng Laboratory (PCL) &nbsp;&nbsp; <sup>3</sup>School of Artificial Intelligence, University of Chinese Academy of Sciences (UCAS)<br>
<sup>4</sup>King Abdullah University of Science and Technology (KAUST)<br>
<sup>*</sup>Corresponding authors

[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

</div>

## Overview

Grounding-TTA adapts a visual grounding model to unlabeled image–query pairs at test time. Two complementary views encourage the model to localize the referred object when either its most attended cues or the surrounding context changes.

![Grounding-TTA uses complementary token masks and weights the two consistency losses using internal-state divergence.](overview.png)

## Method preview

[grounding_tta.py](grounding_tta.py) illustrates selected operations in PyTorch using precomputed tensors for a single image–query pair. This preview omits the backbone, data pipeline, checkpoints, adaptation loop, and benchmark evaluation scripts. It cannot reproduce the reported experiments on its own.

### Hierarchical intra-token masking

At each selected layer, `intra_token_masking` uses that layer’s head-averaged localization attention to select visual and text tokens. It replaces a random subset of the selected feature channels with Gaussian noise.

| Branch | Selected tokens | Learning objective |
| --- | --- | --- |
| Context-to-Instance (C2I) | $s_i > \tau$ | Recover target evidence from context when highly attended cues are perturbed. |
| Instance-to-Context (I2C) | $s_i \leq \tau$ | Maintain localization as contextual cues change. |

### Internal-state-driven adaptive weighting

`internal_state_divergence` takes **K = 10** paired stochastic samples. Each branch supplies a tensor of shape `[K, d]`, where each row is a localization representation. The function joins corresponding rows and computes a regularized log-determinant score $D$ using base 10.

`adaptive_weights` compares $D$ with its supplied exponential moving average $\gamma$. The branches receive equal weight when $D = \gamma$. Higher values relative to $\gamma$ increase the I2C weight, and lower values increase the C2I weight.

### Bi-contextual self-consistency learning

`bi_contextual_loss` combines the two branch losses. Each loss measures consistency between the unmasked view and one masked view.

$$
\mathcal{L} = w_{\mathrm{C2I}} \mathcal{L}_{\mathrm{C2I}} + w_{\mathrm{I2C}} \mathcal{L}_{\mathrm{I2C}}.
$$

## Acknowledgments

We thank the authors of [CLIP-VG](https://github.com/linhuixiao/CLIP-VG), [TransVG](https://github.com/djiajunustc/TransVG), and [OneRef](https://github.com/linhuixiao/OneRef) for their work on visual grounding.

## Contact

For questions regarding the paper or code, please contact `yangxianbin2025@ia.ac.cn` or open an issue in this repository.
