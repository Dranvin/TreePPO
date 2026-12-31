# Third-party notices

The repository retains copyright and license notices in the source files. TreePPO adapts the following Apache-2.0 projects.

| Project | Location | Use in TreePPO |
| --- | --- | --- |
| [verl](https://github.com/verl-project/verl) | [third_party/verl](third_party/verl) | Training infrastructure with changes for multi-turn rollouts, policy updates and task validation |
| [Search-R1](https://github.com/PeterGriffinJin/Search-R1) | [Search integration](environment/search/search_r1_patches) | Search interaction, retrieval and QA reward handling |
| [verl-agent / GiGPO](https://github.com/langfengQ/verl-agent) | [Task prompts](environment/prompts) | ALFWorld and WebShop prompt and action conventions |

The repository includes the [Apache License 2.0](LICENSE). See individual files for additional authors and notices.

## External resources

Download models, datasets, search indexes and simulators from their respective providers. Their terms apply separately to use and redistribution.

- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2) and [FlashRAG datasets](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets)
- [ALFWorld](https://github.com/alfworld/alfworld) and [WebShop](https://github.com/princeton-nlp/WebShop)
