<div align="center">

# CASTER Commentary

**Tag-Conditioned Retrieval-Augmented Commentary Assistance in Replay-Aligned *StarCraft: Brood War* Segments**

[![Dataset](https://img.shields.io/badge/🤗%20Dataset-kimd00%2FCASTER-yellow.svg)](https://huggingface.co/datasets/kimd00/CASTER)
[![Benchmark Repo](https://img.shields.io/badge/GitHub-CASTER%20Benchmark-181717.svg?logo=github)](https://github.com/kimd0/CASTER)
[![Dataset Paper](https://img.shields.io/badge/DOI-10.1145%2F3767308.3838638-blue.svg)](https://doi.org/10.1145/3767308.3838638)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20FlashAttention%202-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

[Method](#method) • [Repository Structure](#repository-structure) • [Data](#data) • [Run](#run)

</div>

## Method

- We generate one English commentary line per replay segment, given its boundaries, discourse tag, and replay context. We include the preceding commentary when available.
- We train the replay encoder to match the pairwise cosine similarities of commentary embeddings using Pearson correlation.
- For each test segment, we retrieve examples from training and validation matches. We compare retrieval with and without a same-tag filter, keeping the target tag in both prompts.

## Repository Structure

```text
.
├── caster_commentary/                        # data, retrieval, generation, evaluation, training, experiments
├── configs/
│   ├── shared_defaults.yaml                  # Shared paths, retrieval settings, and evaluation metrics
│   ├── compare_commentary_models.yaml        # Model comparison suite (zero-shot, random, retrieval)
│   ├── compare_retrievers_gpt_oss_120b.yaml  # Retriever ablation suite (Random, BM25, Dense)
│   └── generate_with_finetuned_llama.yaml    # Evaluation configs for the SFT Llama 3.1 8B checkpoint
├── dataset_tagged_simple/                    # Prepared inputs, supplied separately
│   ├── train.jsonl                           # Segment-level training split
│   ├── valid.jsonl                           # Segment-level validation split
│   └── test.jsonl                            # Segment-level test split
├── generate_commentary.py                    # Main inference & experiment runner
├── train_context_retriever.py                # Dense retriever distillation / training script
├── finetune_llama_commentary.py              # Multi-GPU SFT script for Llama 3.1 8B
├── requirements.txt                          # Core dependencies for inference & retrieval
└── requirements-sft.txt                      # Additional dependencies for Llama 3.1 8B SFT
```

## Data

- Place the prepared segment files `train.jsonl`, `valid.jsonl`, and `test.jsonl` in `dataset_tagged_simple/`. Each row contains `match_id`, `seg_index`, `tag`, `current_state_context`, and reference `commentary`.
- Retriever training also uses `refined_embedding` or `embedding`. Paths and evaluation metrics are in [shared_defaults.yaml](configs/shared_defaults.yaml).

## Run

- Install the core dependencies with `pip install -r requirements.txt`. OpenRouter runs read `OPENROUTER_API_KEYS`.
- Generate a zero-shot baseline.

  ```bash
  python generate_commentary.py --config configs/compare_commentary_models.yaml --experiment llama_3.1_8b__zeroshot
  ```

- Experiment suites cover [four frozen generators](configs/compare_commentary_models.yaml), [retrieval methods with GPT-OSS-120B](configs/compare_retrievers_gpt_oss_120b.yaml), and [fine-tuned Llama](configs/generate_with_finetuned_llama.yaml).
- Train the retriever with `accelerate launch train_context_retriever.py` (CUDA and FlashAttention 2).
- Fine-tune `meta-llama/Llama-3.1-8B-Instruct` on a multi-GPU Linux system.

  ```bash
  pip install -r requirements-sft.txt
  python finetune_llama_commentary.py
  ```
