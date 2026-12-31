# Training TreePPO

The presets target a single Linux host with eight GPUs. Run commands from the repository root in a Python 3.12 environment. The launcher adds the bundled verl fork to `PYTHONPATH`.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install vllm==0.8.5.post1 packaging ninja
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -r requirements-train.txt
python train.py search --size 3B --dry-run
```

FlashAttention compilation requires a compatible CUDA toolkit and compiler. Use separate environments for the task services. Run the commands in each task section from the project root. Start the corresponding service in a separate shell before training. Set `--url` for an existing endpoint. For retrieval, include the path `/retrieve`. For interactive tasks, use the base URL.

## Training presets

These presets reconstruct the full TreePPO training schedule. Total steps include critic warm-up. QA starts with a fresh warm-up. Some earlier runs loaded a separate warm-up checkpoint.

| Task | CLI task | Tasks per step | Warm-up steps | Warm-up trunks + branches | Joint trunks + mean branches | Total steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Multi-hop QA](#multi-hop-qa) | `search` | 256 | 25 | 2 + 4 | 2 + 4 | 150 |
| [ALFWorld](#alfworld) | `alfworld` | 32 | 30 | 8 + 8 | 4 + 4 | 150 |
| [WebShop](#webshop) | `webshop` | 32 | 30 | 8 + 8 | 4 + 4 | 120 |

## Running a 7B actor with a 3B critic

The default critic follows the actor size. For the model pairing used in the paper, download [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) into a local directory and supply it explicitly. The example below assumes the QA data and service described in the next section are ready.

```bash
export CRITIC=/path/to/Qwen2.5-3B-Instruct
python train.py search --size 7B --critic "$CRITIC" --check
python train.py search --size 7B --critic "$CRITIC" --gpus 8 --seed 42
```

Use the same flags with `alfworld` or `webshop` after preparing that environment. By default the 7B actor loads [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). Override model paths with `--actor`, `--critic`, and `--encoder`. Use trusted local Hugging Face directories.

## Multi-hop QA

Use [FlashRAG](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets)-style HotpotQA JSONL with `question`, `golden_answers`, `id` and `metadata.level`. Check that IDs are unique within each split. Supply a separate held-out validation file with the same question and answer fields. The builder samples 20,000 training examples with a 2:6:2 easy/medium/hard mix and seed 42. It rejects exact question overlap with the validation file. This validation split monitors training. Prepare the four benchmark test sets separately for evaluation.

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

**Training shell**

```bash
python train.py search --size 3B --check
python train.py search --size 3B --gpus 8 --seed 42
```

## ALFWorld

Acquire the [ALFWorld](https://github.com/alfworld/alfworld) TextWorld games. Set `GAMES` to the `json_2.1.1` directory containing `train`, `valid_seen` and `valid_unseen`. Prepare data in the training environment. Run the server in an ALFWorld environment with TextWorld, FastAPI and Uvicorn. Use the same game tree for both commands.

```bash
export GAMES=/path/to/json_2.1.1
python -m data.data_process.prepare_alfworld_data --input-dir "$GAMES"
python -m environment.alfworld.server --data-root "$GAMES" --workers 32 --port 8009
```

**Training shell**

```bash
python train.py alfworld --size 3B --check
python train.py alfworld --size 3B --gpus 8
```

The builder exports all eligible games in each split. The launcher defaults to `valid_seen`. To use the unseen split, pass `--val data/alfworld/valid_unseen.parquet` to both commands. The paper reports 1,000 training and 134 test tasks. Verify the split IDs and counts before comparing results. To train on a subset, pass its Parquet file with `--train`.

## WebShop

Place an upstream [WebShop](https://github.com/princeton-nlp/WebShop) installation under `environment/webshop/WebShop` with its product data and search index. Follow the upstream Java and Pyserini setup and install Flask. Export goals and start the server in that environment. The seed and catalog size must agree so session IDs identify the same goals. The example uses the small catalog.

```bash
python data/data_process/webshop_export_goals.py --num-products 1000 --seed 233
python -m environment.webshop.server --num-products 1000 --seed 233 --port 8008
```

**Training shell**

```bash
python -m data.data_process.prepare_webshop_data --seed 42
python train.py webshop --size 3B --check
python train.py webshop --size 3B --gpus 8
```

Each product can have several goals. The builder shuffles the exported goals, holds out 256 by default and uses the remainder for training. The paper’s 1,024/256 counts require 1,280 eligible goals. The environment seed (`233` here) controls goal generation. The split seed (`42`) controls the shuffle.

For WebShop, validation reports the mean product-match reward in `val/test_score/webshop`. Multiply by 100 for the score on a 0–100 scale. The actor uses the continuous reward, while APVT records a binary success when the final reward is at least `1 - 1e-6`. For ALFWorld, the trainer scales binary critic targets by 10 and rescales predictions for advantage estimation.

## Run configuration

Use `--train` and `--val` to point to prepared Parquet files. The launcher writes the resolved configuration to `run.json` in a fresh run directory under `outputs/` or at `--output`. Keep checkpoints and APVT state together. Console logging is on by default. For Weights & Biases, authenticate separately and pass `--wandb`.

`--check` checks input paths, Parquet schemas, minimum row counts, imports and configuration. Check service connectivity, GPU memory and distributed execution on your training host separately.

Steps start at 1. Joint updates begin at step 26 for QA and 31 for the interactive tasks. The stopping boundary is exclusive, so a limit of 151 runs 150 updates. [config.json](../config.json) sets both the discount and GAE trace decay to 1.

## How APVT counts branches

A trunk writes its return to every visited node, starting at the root. A continuation writes to the branch point and each new suffix node. For example, if a trunk follows A → B → C and a branch starts at B and ends at D, the branch updates B and D. The root and A retain their original counts. The actor can still train on the inherited tokens.

Appendix B.2 includes inherited ancestors in the write set. The [implementation](../recipe/tree_ppo/tree_tools/mcts_branching/semantic_tree.py) starts at the branch point, which changes the targets at earlier nodes. The [branch test](../tests/test_treeppo.py) checks the counts after saving and reloading the tree.

During joint training, the [critic target](../recipe/tree_ppo/tree_tools/mcts_branching/targets.py) combines the current outcome (weight 0.8) with the mean of other returns at the node (weight 0.2). It subtracts the current outcome only where that rollout contributed a visit. When no other visit remains, the trainer uses the current outcome alone.

## Branch budgets

The [allocator](../recipe/tree_ppo/tree_tools/mcts_branching/question_budget.py) ranks eligible questions by mean critic value. For at least three scored questions, the middle third rounded down gets six branches per question. The outer groups get three each, plus one for randomly selected questions to bring the average to four. For 32 scored questions this gives 10 with six, 20 with three and two with four.

Questions with candidates but no finite scores get four branches, as do scored questions when fewer than three have finite scores. During joint training the allocator omits questions with no candidates. During fixed-budget warm-up it includes all supplied roots. It samples without replacement within each of up to two passes and restarts unfilled slots at the root.
