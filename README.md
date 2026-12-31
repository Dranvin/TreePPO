# TreePPO

[![ICLR 2027](https://img.shields.io/badge/ICLR_2027-Accepted-285D87)](https://openreview.net/forum?id=NUpYeIRbkw)
[![License](https://img.shields.io/badge/License-Apache_2.0-26734D)](LICENSE)

**[TreePPO: Learning from Trees and Exploring with Critics for Multi-Turn LLM Agents](https://openreview.net/forum?id=NUpYeIRbkw)**

Wenbin Duan, Shasha Guo, Tao He, Liang Pang, Zihao Wei, Yunhan Jiang, Xiaoqian Sun, Huawei Shen

[Quick start](#quick-start) · [Documentation](docs/training.md) · [Citation](#citation)

## Overview

TreePPO trains multi-turn LLM agents with an **Action-Prefix Value Tree (APVT)**. The tree pools returns at shared action prefixes across training iterations. A critic learns from these returns. Its value estimates serve as baselines for turn-level advantages and guide rollout allocation toward tasks of intermediate difficulty.

![TreePPO training pipeline showing how APVT supplies critic targets and the critic allocates rollout branches across tasks](docs/assets/treeppo-overview.png)

*Figure 2. Rollouts supply new outcomes to the tree. The critic uses the updated tree to guide further exploration.*

## Quick start

Preview the Multi-hop QA configuration with Python 3.12 on CPU.

```bash
git clone https://github.com/Dranvin/TreePPO.git
cd TreePPO
python train.py search --size 3B --dry-run
```

Run the CPU tests with NumPy.

```bash
python -m pip install numpy==2.2.6
python -m unittest discover -s tests -v
```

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
