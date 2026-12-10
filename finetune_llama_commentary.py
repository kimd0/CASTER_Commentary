"""Full fine-tuning of Llama 3.1 on tagged CASTER commentary.

Run directly on Linux to use all visible CUDA GPUs, or launch with torchrun.
The exported model is used by configs/generate_with_finetuned_llama.yaml.
"""

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-file", type=Path, default=Path("dataset_tagged_simple/train.jsonl")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/llama_commentary_sft"))
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.train_file.is_file():
        parser.error(f"Training file does not exist: {args.train_file}")
    if args.epochs <= 0 or args.learning_rate <= 0:
        parser.error("Epochs and learning rate must be positive.")
    if "LOCAL_RANK" not in os.environ and "WORLD_SIZE" not in os.environ:
        from torch.cuda import device_count

        gpu_count = device_count()
        if gpu_count < 2:
            parser.error("Full-shard training requires at least two visible CUDA GPUs.")
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={gpu_count}",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ],
        )

    if "LOCAL_RANK" not in os.environ or int(os.environ.get("WORLD_SIZE", "1")) < 2:
        parser.error("Distributed training requires a local rank and at least two processes.")

    # Unsloth reads these settings at import time. Its compiler conflicts with flattened FSDP parameters.
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    os.environ.setdefault("UNSLOTH_DISABLE_FAST_GENERATION", "1")
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True,max_split_size_mb:128,garbage_collection_threshold:0.8",
    )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    from caster_commentary.training.llama_sft import train

    train(args)


if __name__ == "__main__":
    main()
