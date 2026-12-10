"""Full-shard Llama training with a paged 8-bit AdamW optimizer."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from uuid import uuid4

# Unsloth patches Transformers and must be imported first.
from unsloth import FastLanguageModel

import bitsandbytes as bnb
import torch
import torch._dynamo
from accelerate.utils import broadcast_object_list
from datasets import Dataset
from torch.distributed.fsdp import FullOptimStateDictConfig, FullStateDictConfig
from transformers import Trainer, TrainingArguments, set_seed

from .sft_examples import ResponseCollator, training_examples


class PagedAdamWTrainer(Trainer):
    def create_optimizer(self):
        if self.optimizer is None:
            model = self.model_wrapped if self.model_wrapped is not None else self.model
            decay_names = set(self.get_decay_parameter_names(model))
            groups = [
                {"params": [], "weight_decay": self.args.weight_decay},
                {"params": [], "weight_decay": 0.0},
            ]
            for name, param in model.named_parameters():
                if param.requires_grad:
                    group = groups[0] if name in decay_names else groups[1]
                    group["params"].append(param)
            self.optimizer = bnb.optim.PagedAdamW8bit(
                groups,
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
            )
        return self.optimizer


def training_arguments(args, example_count: int) -> TrainingArguments:
    world_size = int(os.environ["WORLD_SIZE"])
    total_steps = math.ceil(args.epochs * math.ceil(example_count / world_size))
    return TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=0.0,
        warmup_steps=max(1, int(0.03 * total_steps)),
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        logging_steps=10,
        logging_first_step=True,
        save_strategy="no",
        remove_unused_columns=False,
        # The weights are loaded at compute precision. Trainer AMP can upcast them during sharding.
        bf16=False,
        fp16=False,
        tf32=True,
        report_to=[],
        dataloader_pin_memory=False,
        seed=args.seed,
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"],
            "activation_checkpointing": True,
            "limit_all_gathers": True,
            "forward_prefetch": False,
            "backward_prefetch": "backward_post",
            "cpu_ram_efficient_loading": True,
            "sync_module_states": True,
            "use_orig_params": False,
            "state_dict_type": "SHARDED_STATE_DICT",
        },
        ddp_backend="nccl",
        ddp_find_unused_parameters=False,
        torch_empty_cache_steps=1,
    )


def export_checkpoint(trainer, tokenizer, directory: Path) -> None:
    # Every rank participates in gathering the full weights for from_pretrained().
    plugin = trainer.accelerator.state.fsdp_plugin
    if plugin is None:
        raise RuntimeError("Full-shard training did not initialize an FSDP plugin.")
    plugin.state_dict_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    plugin.optim_state_dict_config = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
    plugin.set_state_dict_type("FULL_STATE_DICT")
    stage_name = [f".final-{uuid4().hex}" if trainer.is_world_process_zero() else None]
    broadcast_object_list(stage_name)
    staging = directory.with_name(stage_name[0])
    trainer.save_model(str(staging))

    error = [None]
    if trainer.is_world_process_zero():
        try:
            tokenizer.save_pretrained(str(staging))
            weights = staging / "model.safetensors"
            if weights.is_file():
                shards = [weights]
            else:
                index = json.loads((staging / "model.safetensors.index.json").read_text())
                shards = [staging / name for name in set(index["weight_map"].values())]
            if (
                not (staging / "config.json").is_file()
                or not shards
                or not all(p.stat().st_size for p in shards)
            ):
                raise RuntimeError("Incomplete Hugging Face model export")
            staging.rename(directory)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            error[0] = f"Could not publish checkpoint {directory}: {exc}"
    broadcast_object_list(error)
    if error[0]:
        raise RuntimeError(error[0])


def train(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Full-shard Llama training requires CUDA.")
    if (args.output_dir / "final").exists():
        raise FileExistsError(
            f"A final export already exists in {args.output_dir}. Choose another output directory."
        )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch._dynamo.config.disable = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    set_seed(args.seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=3072,
        dtype=dtype,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=True,
        device_map={"": "cpu"},
        trust_remote_code=False,
        use_gradient_checkpointing=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.config.use_cache = False
    examples = Dataset.from_list(
        list(training_examples(args.train_file, tokenizer, max_length=2944, max_target_length=256))
    )
    if len(examples) == 0:
        raise ValueError(f"No labeled training examples in {args.train_file}")
    trainer = PagedAdamWTrainer(
        model=model,
        args=training_arguments(args, len(examples)),
        train_dataset=examples,
        data_collator=ResponseCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    trainer.train()
    export_checkpoint(trainer, tokenizer, args.output_dir / "final")
