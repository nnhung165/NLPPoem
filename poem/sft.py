"""Khối 5 — SFT LoRA on PhoGPT-4B-Chat (optional, Week 3).

Red lines respected: plain ``peft`` (no Unsloth/MPT incompatibility),
4-bit NF4 via bitsandbytes, SDPA attention, original PhoGPT tokenizer.
"""
from __future__ import annotations

import json
from pathlib import Path

from .constants import MODEL_NAME, OUTPUTS, PROMPTS
from .prompts import build_instruction
from .schema import Poem


def build_sft_examples(poems, tokenizer=None, few_shot: bool = False) -> list[dict]:
    rows = []
    for poem in poems:
        if not poem.valid_shape:
            continue
        instruction = build_instruction(poem.title or "một chủ đề tự chọn",
                                        poem.genre, few_shot=few_shot)
        response = poem.text()
        if tokenizer is not None and getattr(tokenizer, "chat_template", None):
            messages = [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": response},
            ]
            try:
                text = tokenizer.apply_chat_template(messages, tokenize=False)
            except Exception:
                text = f"### Câu hỏi: {instruction}\n### Trả lời: {response}"
        else:
            text = f"### Câu hỏi: {instruction}\n### Trả lời: {response}"
        rows.append(
            {
                "id": poem.id,
                "genre": poem.genre,
                "instruction": instruction,
                "response": response,
                "text": text,
            }
        )
    return rows


def write_sft_dataset(poems, out_path: Path = OUTPUTS / "sft_data.jsonl",
                      tokenizer=None) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_sft_examples(poems, tokenizer=tokenizer)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def train_lora(
    train_file: Path = OUTPUTS / "sft_data.jsonl",
    model_name: str = MODEL_NAME,
    output_dir: Path = OUTPUTS / "lora_adapter_v1",
    epochs: int = 1,
    batch_size: int = 1,
    grad_accum: int = 8,
    lr: float = 2e-4,
    max_seq_length: int = 1024,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    save_steps: int = 50,
    early_stopping_patience: int = 2,
):
    """Minimal, Kaggle-friendly LoRA SFT loop (reference implementation)."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
    )
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["Wqkv", "out_proj", "up_proj", "down_proj"],  # MPT names
    )
    model = get_peft_model(model, peft_config)

    dataset = load_dataset("json", data_files=str(train_file), split="train")
    # 90/10 split for early stopping (val loss), independent of the test set.
    split = dataset.train_test_split(test_size=0.1, seed=20241202)
    train_ds, val_ds = split["train"], split["test"]

    base_args = dict(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        logging_steps=10,
        save_steps=save_steps,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataset_text_field="text",
        report_to="none",
        fp16=True,
        optim="paged_adamw_8bit",
    )
    try:
        args = SFTConfig(max_seq_length=max_seq_length, **base_args)
    except TypeError:
        # Newer TRL renamed the field to max_length.
        args = SFTConfig(max_length=max_seq_length, **base_args)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=args,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return output_dir
