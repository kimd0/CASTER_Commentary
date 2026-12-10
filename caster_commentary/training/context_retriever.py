"""Train the replay-context retriever from prepared segments and teacher embeddings."""
import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from functools import partial

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn_f
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

torch.backends.cuda.matmul.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters of the PCC-only student encoder run."""

    model_name: str = "Qwen/Qwen3-Embedding-0.6B"
    train_file: str = "dataset_tagged_simple/train.jsonl"
    valid_file: str = "dataset_tagged_simple/valid.jsonl"
    output_dir: str = "checkpoints/qwen3_embedding_pcc_only_random"
    max_length: int = 3072
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-5
    weight_decay: float = 0.05
    epochs: int = 10
    seed: int = 42
    warmup_ratio: float = 0.15
    max_grad_norm: float = 1.0
    eval_every: int = 1
    save_interval: int = 1
    num_workers: int = 4
    log_every: int = 20
    use_gradient_checkpointing: bool = True
    use_wandb: bool = False


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def all_gather_with_grad(x: Tensor) -> Tensor:
    """Gather student vectors across devices while preserving autograd."""
    if not dist.is_available() or not dist.is_initialized():
        return x
    return torch.cat(dist_nn_f.all_gather(x), dim=0)


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
        ]


class QwenEmbedderTrain(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = last_token_pool(outputs.last_hidden_state, attention_mask)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings


class StarCraftStateDataset(Dataset):
    """Pair the replay and previous commentary context with its teacher vector."""

    def __init__(self, file_path: str):
        self.data = []

        print(f"Loading data from {file_path}...")
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)

                target_emb = entry.get("refined_embedding") or entry.get("embedding")
                if not target_emb:
                    continue

                prev_ctx = entry.get("previous_state_context", "").strip()
                prev_comment = entry.get("previous_commentary", "").strip()
                curr_ctx = entry.get("current_state_context", "").strip()

                text_input = ""
                if prev_ctx:
                    text_input += f"{prev_ctx}\n"
                    text_input += f"## Previous Commentary: {prev_comment}\n"
                text_input += curr_ctx

                if not text_input.strip():
                    continue

                self.data.append(
                    {
                        "text": text_input.strip(),
                        "teacher_emb": torch.tensor(target_emb, dtype=torch.float32),
                    }
                )

        print(f"Loaded {len(self.data)} valid segments.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]


def build_train_sampler(train_ds, accelerator):
    return DistributedSampler(
        train_ds,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        shuffle=True,
        drop_last=True,
    )


def collate_fn(batch, tokenizer, max_length: int):
    texts = [item["text"] for item in batch]
    teacher_embs = torch.stack([item["teacher_emb"] for item in batch])

    tokenized = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )
    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "teacher_embs": teacher_embs,
    }


def move_batch_to_device(batch: dict, device: torch.device):
    for k in ("input_ids", "attention_mask", "teacher_embs"):
        if k in batch and torch.is_tensor(batch[k]):
            batch[k] = batch[k].to(device, non_blocking=True)
    return batch


def similarity_matrices(student_emb: Tensor, teacher_emb: Tensor):
    student_emb = student_emb.float()
    teacher_emb = F.normalize(teacher_emb.float(), p=2, dim=1)
    sim_student = torch.matmul(student_emb, student_emb.T)
    sim_teacher = torch.matmul(teacher_emb, teacher_emb.T)
    return sim_student, sim_teacher


def upper_triangle_values(matrix: Tensor):
    batch_size = matrix.size(0)
    if batch_size <= 1:
        return matrix.new_zeros((1,), requires_grad=False)
    mask = torch.triu(
        torch.ones(batch_size, batch_size, device=matrix.device, dtype=torch.bool),
        diagonal=1,
    )
    return matrix[mask]


def vector_pcc_loss(x: Tensor, y: Tensor):
    x = x.reshape(-1).float()
    y = y.reshape(-1).float()
    if x.numel() <= 1:
        return torch.tensor(0.0, device=x.device, requires_grad=True)
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt(torch.sum(x**2)) * torch.sqrt(torch.sum(y**2)) + 1e-8
    return 1.0 - torch.sum(x * y) / denom


def pearson_correlation_loss(student_emb: Tensor, teacher_emb: Tensor):
    """Match pairwise student and teacher cosines over distinct batch items."""
    sim_student, sim_teacher = similarity_matrices(student_emb, teacher_emb)
    flat_student = upper_triangle_values(sim_student)
    flat_teacher = upper_triangle_values(sim_teacher)
    return vector_pcc_loss(flat_student, flat_teacher)


@torch.no_grad()
def evaluate(model, valid_dataloader, accelerator):
    model.eval()
    total_loss = 0.0
    total_batches = 0

    pbar = tqdm(valid_dataloader, desc="Validation", disable=not accelerator.is_main_process)
    for batch in pbar:
        batch = move_batch_to_device(batch, accelerator.device)

        student_local = model(batch["input_ids"], batch["attention_mask"])
        teacher_local = batch["teacher_embs"]

        student = accelerator.gather_for_metrics(student_local)
        teacher = accelerator.gather_for_metrics(teacher_local)

        loss = pearson_correlation_loss(student, teacher)

        if accelerator.is_main_process:
            mean_loss = loss.item()
            total_loss += mean_loss
            total_batches += 1
            pbar.set_postfix({"val_pcc_loss": f"{mean_loss:.4f}"})

    accelerator.wait_for_everyone()
    avg = total_loss / max(total_batches, 1) if accelerator.is_main_process else None

    model.train()
    return avg


def load_replay_encoder(config):
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name, trust_remote_code=True, use_fast=True
    )
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModel.from_pretrained(
        config.model_name,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
    )
    if hasattr(base_model, "config") and hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = False

    if config.use_gradient_checkpointing:
        base_model.gradient_checkpointing_enable()

    model = QwenEmbedderTrain(base_model)

    return model, tokenizer


def build_data_loaders(config, tokenizer, accelerator):
    train_ds = StarCraftStateDataset(config.train_file)
    valid_ds = StarCraftStateDataset(config.valid_file)

    train_sampler = build_train_sampler(train_ds, accelerator)
    valid_sampler = DistributedSampler(
        valid_ds,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        shuffle=False,
        drop_last=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        sampler=train_sampler,
        collate_fn=partial(collate_fn, tokenizer=tokenizer, max_length=config.max_length),
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=(config.num_workers > 0),
        drop_last=True,
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=config.batch_size,
        sampler=valid_sampler,
        collate_fn=partial(collate_fn, tokenizer=tokenizer, max_length=config.max_length),
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=(config.num_workers > 0),
    )

    if not len(train_loader) or not len(valid_loader):
        raise ValueError(
            "Retriever training needs a full training batch and a nonempty validation split."
        )

    return train_loader, valid_loader, train_sampler


def train(config: TrainingConfig) -> None:
    from accelerate import Accelerator

    set_seed(config.seed)
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with=("wandb" if config.use_wandb else None),
    )

    if accelerator.is_main_process and config.use_wandb:
        accelerator.init_trackers(
            project_name="Commentary",
            config=asdict(config),
            init_kwargs={
                "wandb": {
                    "name": "qwen3-emb-0.6B-pcc-only-random",
                    "reinit": True,
                }
            },
        )

    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_cfg = accelerator.state.deepspeed_plugin.deepspeed_config
        ds_cfg["train_micro_batch_size_per_gpu"] = config.batch_size
        ds_cfg["gradient_accumulation_steps"] = config.gradient_accumulation_steps
        ds_cfg["train_batch_size"] = (
            config.batch_size * config.gradient_accumulation_steps * accelerator.num_processes
        )

    model, tokenizer = load_replay_encoder(config)
    train_loader, valid_loader, train_sampler = build_data_loaders(config, tokenizer, accelerator)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    num_update_steps_per_epoch = math.ceil(len(train_loader) / config.gradient_accumulation_steps)
    total_steps = num_update_steps_per_epoch * config.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(config.warmup_ratio * total_steps)),
        num_training_steps=total_steps,
    )

    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    best_val = float("inf")
    update_step = 0

    optimizer.zero_grad(set_to_none=True)
    model.train()

    for epoch in range(config.epochs):
        if accelerator.is_main_process:
            print(f"\nEpoch {epoch + 1}/{config.epochs}")

        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        total_loss = 0.0

        pbar = tqdm(train_loader, disable=not accelerator.is_main_process)
        for batch in pbar:
            batch = move_batch_to_device(batch, accelerator.device)

            with accelerator.accumulate(model):
                student_local = model(batch["input_ids"], batch["attention_mask"])
                teacher_local = batch["teacher_embs"]

                student = all_gather_with_grad(student_local)
                teacher = accelerator.gather(teacher_local)

                loss = pearson_correlation_loss(student, teacher)

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    update_step += 1

                    if (
                        accelerator.is_main_process
                        and config.use_wandb
                        and update_step % config.log_every == 0
                    ):
                        log_payload = {
                            "train_pcc_loss": float(loss.detach().item()),
                            "lr": scheduler.get_last_lr()[0],
                            "epoch": epoch + 1,
                            "update_step": update_step,
                        }
                        accelerator.log(log_payload)

                batch_loss = loss.detach().item()
                total_loss += batch_loss
                pbar.set_postfix(pcc=f"{batch_loss:.4f}")

        if accelerator.is_main_process:
            print(f"Epoch {epoch + 1} mean training PCC loss: {total_loss / len(train_loader):.4f}")

        if (epoch + 1) % config.eval_every == 0:
            avg_val = evaluate(model, valid_loader, accelerator)

            if accelerator.is_main_process:
                print(f"Epoch {epoch + 1} Avg Valid PCC Loss: {avg_val:.4f}")
                if config.use_wandb:
                    accelerator.log({"val_pcc_loss": avg_val, "epoch": epoch + 1})

                if avg_val < best_val:
                    best_val = avg_val
                    print(f"New best val pcc loss: {best_val:.4f} (epoch {epoch + 1})")

        should_save = (epoch + 1) % config.save_interval == 0 or (epoch + 1) == config.epochs

        if should_save:
            accelerator.wait_for_everyone()
            save_path = os.path.join(config.output_dir, f"checkpoint-epoch-{epoch + 1}")
            if accelerator.is_main_process:
                os.makedirs(save_path, exist_ok=True)

                unwrapped = accelerator.unwrap_model(model)
                unwrapped.model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)

                print(f"Saved checkpoint to {save_path}")
            accelerator.wait_for_everyone()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process and config.use_wandb:
        accelerator.end_training()
    if accelerator.is_main_process:
        print("Training Completed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", default=TrainingConfig.train_file)
    parser.add_argument("--valid-file", default=TrainingConfig.valid_file)
    parser.add_argument("--output-dir", default=TrainingConfig.output_dir)
    parser.add_argument("--wandb", action="store_true", help="Enable experiment tracking.")
    args = parser.parse_args()
    train(
        TrainingConfig(
            train_file=args.train_file,
            valid_file=args.valid_file,
            output_dir=args.output_dir,
            use_wandb=args.wandb,
        )
    )
