"""Turn a tagged replay segment into an assistant-only language-model target."""

from __future__ import annotations

from caster_commentary.data.records import iter_jsonl
from caster_commentary.data.segment_context import build_input_text, get_str
from caster_commentary.generation.prompts import TAG_DEFINITIONS

DEFAULT_SYSTEM_PROMPT = """You are an expert StarCraft: Brood War esports caster.
Generate a commentary for the current context.

Rules:
1. Use the information supported by the target context.
2. Match the intent tag.
3. Preserve placeholders such as [PLAYER_1], [PLAYER_2], and [MAP_NAME].
4. Prefer 1-3 sentences.
5. Do not mention the prompt, retrieved examples, or hidden reasoning.
6. Output only the final commentary text."""


def format_sft_prompt(tag: str, context: str) -> str:
    description = TAG_DEFINITIONS.get(tag, "No explicit tag description available.")
    return (
        "[Task] Generate a StarCraft: Brood War commentary.\n"
        f"[Intent Tag] {tag}\n"
        f"[Intent Description] {description}\n\n"
        f"### Target\nContext:\n{context}\nCommentary:"
    ).strip()


def encode_example(
    *,
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    answer: str,
    max_length: int,
    max_target_length: int,
) -> dict | None:
    prompt_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    full_messages = prompt_messages + [{"role": "assistant", "content": answer}]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )

    if not full_text.startswith(prompt_text):
        raise ValueError(
            "Chat template prefix mismatch. Check tokenizer.apply_chat_template behavior for this model."
        )

    response_text = full_text[len(prompt_text) :]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    response_ids = tokenizer(response_text, add_special_tokens=False).input_ids

    if not response_ids:
        return None

    if max_target_length > 0 and len(response_ids) > max_target_length:
        response_ids = response_ids[:max_target_length]

    max_prompt_len = max_length - len(response_ids)
    if max_prompt_len <= 0:
        return None

    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids
    return {"input_ids": input_ids, "labels": labels, "length": len(input_ids)}


def training_examples(path, tokenizer, *, max_length: int, max_target_length: int):
    for line_no, record in iter_jsonl(path):
        tag = get_str(record, "tag")
        answer = get_str(record, "commentary")
        if not tag or tag == "UNKNOWN" or not answer:
            continue
        context = build_input_text(record, mode="train_input")
        if not context:
            continue
        try:
            example = encode_example(
                tokenizer=tokenizer,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                user_prompt=format_sft_prompt(tag, context),
                answer=answer,
                max_length=max_length,
                max_target_length=max_target_length,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}, line {line_no + 1}: could not encode SFT example") from error
        if example is not None:
            yield example


class ResponseCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        tokens = [torch.tensor(example["input_ids"], dtype=torch.long) for example in examples]
        labels = [torch.tensor(example["labels"], dtype=torch.long) for example in examples]
        padded = pad_sequence(tokens, batch_first=True, padding_value=self.pad_token_id)
        lengths = torch.tensor([len(sequence) for sequence in tokens])
        # Llama can use EOS for padding. A real EOS inside the response still needs attention.
        mask = torch.arange(padded.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
        return {
            "input_ids": padded,
            "attention_mask": mask.long(),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
        }
