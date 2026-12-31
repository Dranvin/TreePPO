# TreePPO

[![ICLR 2027](https://img.shields.io/badge/ICLR_2027-Accepted-285D87)](https://openreview.net/forum?id=NUpYeIRbkw)
[![License](https://img.shields.io/badge/License-Apache_2.0-26734D)](LICENSE)

**[TreePPO: Learning from Trees and Exploring with Critics for Multi-Turn LLM Agents](https://openreview.net/forum?id=NUpYeIRbkw)**

Wenbin Duan, Shasha Guo, Tao He, Liang Pang, Zihao Wei, Yunhan Jiang, Xiaoqian Sun, Huawei Shen

[Quick start](#quick-start) · [Training guide](docs/training.md) · [Implementation notes](docs/training.md#how-apvt-counts-branches) · [Citation](#citation)

## Overview

TreePPO trains a critic to estimate the value of intermediate states in multi-turn LLM agents. An **Action-Prefix Value Tree (APVT)** pools returns at shared action prefixes across training iterations. The critic learns from these returns and guides both policy updates and the allocation of rollout branches to tasks of intermediate difficulty.

![TreePPO training pipeline showing how APVT supplies critic targets and the critic allocates rollout branches across tasks](docs/assets/treeppo-overview.png)

*Figure 2. Rollouts supply new outcomes to the tree. The critic learns from these outcomes and guides the next round of exploration.*

This repository contains the TreePPO training recipe, task adapters, data preparation scripts and a modified version of verl. Model weights, benchmark data, retrieval indexes and simulator assets are external. The release covers the full method. It does not include baseline launchers, ablation sweeps or the paper’s complete evaluation pipeline.

## Quick start

Inspect a training configuration with Python 3.12. This command runs on CPU and needs no model downloads or training dependencies.

```bash
git clone https://github.com/Dranvin/TreePPO.git
cd TreePPO
python train.py search --size 3B --dry-run
```

Run the CPU tests for prefix matching, branch updates, critic targets, rollout budgets and launcher settings.

```bash
python -m pip install numpy==2.2.6
python -m unittest discover -s tests -v
```

## Training

Follow the [training guide](docs/training.md) to prepare a Linux CUDA environment, data and task services. Each task uses the same [launcher](train.py). These presets include critic warm-up in the total step count.

| Task | CLI task | Tasks per step | Warm-up steps | Warm-up trunks + branches | Joint trunks + mean branches | Total steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Multi-hop QA](docs/training.md#multi-hop-qa) | `search` | 256 | 25 | 2 + 4 | 2 + 4 | 150 |
| [ALFWorld](docs/training.md#alfworld) | `alfworld` | 32 | 30 | 8 + 8 | 4 + 4 | 150 |
| [WebShop](docs/training.md#webshop) | `webshop` | 32 | 30 | 8 + 8 | 4 + 4 | 120 |

For the paper’s **7B actor and 3B critic**, supply the 3B model explicitly. Otherwise the critic defaults to the actor model.

```bash
python train.py search --size 7B --critic /path/to/Qwen2.5-3B-Instruct --gpus 8
```

These are reconstructed presets. Some earlier QA runs used separately prepared warm-up checkpoints. The [implementation notes](docs/training.md#how-apvt-counts-branches) describe how the released code updates branch statistics and how that differs from Appendix B.2.

## Citation

```bibtex
@inproceedings{duan2027treeppo,
  title     = {{TreePPO}: Learning from Trees and Exploring with Critics for Multi-Turn {LLM} Agents},
  author    = {Duan, Wenbin and Guo, Shasha and He, Tao and Pang, Liang and Wei, Zihao and Jiang, Yunhan and Sun, Xiaoqian and Shen, Huawei},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=NUpYeIRbkw}
}
```

## Acknowledgments

TreePPO builds on [verl](https://github.com/verl-project/verl), [Search-R1](https://github.com/PeterGriffinJin/Search-R1) and [verl-agent (GiGPO)](https://github.com/langfengQ/verl-agent). We thank their authors and the maintainers of ALFWorld and WebShop.

## License

TreePPO is released under the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY.md) for upstream code and external assets.
