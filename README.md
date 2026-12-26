# TreePPO

**[TreePPO: Learning from Trees and Exploring with Critics for Multi-Turn LLM Agents](https://openreview.net/forum?id=NUpYeIRbkw)**

Accepted at ICLR 2027

Wenbin Duan, Shasha Guo, Tao He, Liang Pang, Zihao Wei, Yunhan Jiang, Xiaoqian Sun, Huawei Shen

TreePPO trains a critic on returns from trajectories that share action prefixes. The critic then allocates more rollout branches to tasks of intermediate difficulty. New trajectories update the Action-Prefix Value Tree (APVT) across training iterations.

![TreePPO training pipeline showing how the APVT supplies critic targets and the critic allocates rollout branches across tasks](docs/assets/treeppo-overview.png)

*Figure 2. The TreePPO training pipeline. The upper panel shows how trajectories contribute to the APVT. The lower panel shows how the critic guides exploration and provides turn-level advantages.*

## Training code

This repository includes training code for Multi-hop QA, ALFWorld and WebShop with Qwen2.5-Instruct. The release has one training entry point. It contains the task adapters, a modified version of verl, and the data preparation scripts. Weights, data, indexes, environment assets and run artifacts are external.

## Training environment

Run from this directory on a Linux CUDA host. Use a fresh Python 3.12 environment. The reference setup uses one node with eight GPUs. The long interactive contexts can require substantial GPU memory. The launcher loads the included verl fork through PYTHONPATH.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install vllm==0.8.5.post1 packaging ninja
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -r requirements-train.txt
python train.py search --size 3B --dry-run
```

FlashAttention compilation requires a compatible CUDA toolkit and compiler. Use separate environments for the task services. Run the commands in each task section from the project root. Start the corresponding service in a separate shell before training. Set `--url` for an existing endpoint. For retrieval, include the path `/retrieve`. For interactive tasks, use the base URL.

## Multi-hop QA

Use FlashRAG-style HotpotQA JSONL with question, golden_answers, id and metadata.level. Supply a separate held-out validation file with the same question and answer fields. The builder samples 20,000 training examples with a 2:6:2 easy/medium/hard mix and seed 42. It rejects exact question overlap with the validation file. The validation builder is for monitoring training. It does not construct the paper's four test sets.

```bash
python data/data_process/prepare_hotpotqa_balanced.py --raw /path/to/train.jsonl --validation /path/to/heldout.jsonl
```

The retrieval service requires a matching Wiki-18 E5 FAISS index and passage corpus. Install CUDA PyTorch, FAISS and the packages from environment/search/setup/requirements.txt in its own environment. Reserve a separate GPU for the encoder or run this service on a separate host with an appropriate secure endpoint. The bundled service listens on loopback.

```bash
python environment/search/setup/start_searchr1_retriever_port.py \
  --server-path environment/search/search_r1_patches/search_r1/search/retrieval_server.py \
  --index_path /path/to/e5.index --corpus_path /path/to/wiki18.jsonl \
  --retriever_model intfloat/e5-base-v2 --port 8003
```

In the training environment run

```bash
python train.py search --size 3B --check
python train.py search --size 3B --gpus 8 --seed 42
```

## ALFWorld

Acquire the upstream ALFWorld TextWorld games. Set GAMES to the json_2.1.1 directory containing train, valid_seen and valid_unseen. Prepare data in the training environment. Run the server in an ALFWorld environment with TextWorld, FastAPI and Uvicorn. Use the same game tree for both commands.

```bash
export GAMES=/path/to/json_2.1.1
python -m data.data_process.prepare_alfworld_data --input-dir "$GAMES"
python -m environment.alfworld.server --data-root "$GAMES" --workers 32 --port 8009
```

In the training environment run

```bash
python train.py alfworld --size 3B --check
python train.py alfworld --size 3B --gpus 8
```

The default validation split is valid_seen. Supply --val to select a different prepared file.

## WebShop

Place an upstream WebShop installation under environment/webshop/WebShop with its product data and search index. Follow the upstream Java and Pyserini setup and install Flask. Export goals and start the server in that environment. The seed and catalog size must agree so session IDs identify the same goals. The example uses the small catalog.

```bash
python data/data_process/webshop_export_goals.py --num-products 1000 --seed 233
python -m environment.webshop.server --num-products 1000 --seed 233 --port 8008
```

In the training environment run

```bash
python -m data.data_process.prepare_webshop_data --seed 42
python train.py webshop --size 3B --check
python train.py webshop --size 3B --gpus 8
```

## Run configuration

Use --size 7B for Qwen2.5-7B-Instruct. The actor and critic default to the same base model. To match the paper’s 7B actor experiments, pass `--critic /path/to/Qwen2.5-3B-Instruct` to use a 3B critic. Supply local Hugging Face directories with --actor, --critic and --encoder. Use trusted model sources. Use --train and --val for prepared Parquet files. Console logging is enabled by default. To use W&B, authenticate externally and pass --wandb. Keep credentials outside the source tree.

The launcher creates a fresh output directory under outputs or at --output and records the resolved configuration in run.json. Use a different path for each run. Keep APVT state and checkpoints together.

| Task | Questions per step | Warm-up steps | Warm-up trunks + branches | Joint trunks + mean branches | Final step |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multi-hop QA | 256 | 25 | 2 + 4 | 2 + 4 | 150 |
| ALFWorld | 32 | 30 | 8 + 8 | 4 + 4 | 150 |
| WebShop | 32 | 30 | 8 + 8 | 4 + 4 | 120 |

These are reconstructed training presets. Step counts include frozen-actor warm-up. QA starts a fresh 25-step warm-up with a fixed 2 + 4 budget. Historical runs also used separately prepared warm-up checkpoints. The presets use the paper's unit GAE discount and trace decay. Raw configuration counters include the first joint step and an exclusive stopping boundary. Exact seed-level reproduction also depends on the dataset split, service assets and sampling stack.

The critic learns from the current binary outcome with weight 0.8 and the remaining APVT mean with weight 0.2. If no independent observation remains, the target uses the current outcome. ALFWorld scales critic targets by 10 and converts predictions back for advantage estimation. WebShop retains continuous actor scores and binary success for APVT. In joint training the middle third by critic rank receives six branches, the outer groups three, with remainder handling for the batch budget. Sampling uses up to two passes without replacement within each pass. Unfilled slots restart from the root.

## Checks and dependencies

--dry-run prints the resolved configuration using only Python. --check reads the Parquet schemas, checks row counts and imports the trainer. Neither checks service connectivity, GPU memory or distributed execution. Validate those on the target host before a full run.

The included framework code is adapted from verl and Search-R1. The modified training path integrates turn-level policy updates, persistent APVT supervision and tree rollouts. Original source notices and LICENSE accompany this distribution. Obtain external models, datasets and simulator dependencies under their respective terms.
