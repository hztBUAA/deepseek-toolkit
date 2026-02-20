"""
Fine-tuning pipeline — LoRA, QLoRA, and full fine-tuning for DeepSeek models.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
except ImportError:
    yaml = None


@dataclass
class FinetuneConfig:
    """Configuration for fine-tuning."""

    data_path: str = ""
    model_name: str = "deepseek-ai/DeepSeek-V2.5"
    method: str = "lora"  # lora, qlora, full
    output_dir: str = "./output"
    config_path: Optional[str] = None
    resume_from: Optional[str] = None

    # Training hyperparameters
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_length: int = 2048
    gradient_accumulation_steps: int = 4
    save_steps: int = 100
    logging_steps: int = 10
    eval_steps: int = 100

    # LoRA parameters
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: Optional[list[str]] = None

    # QLoRA parameters
    qlora_bits: int = 4
    qlora_double_quant: bool = True
    qlora_quant_type: str = "nf4"

    # Data
    eval_data_path: Optional[str] = None
    eval_ratio: float = 0.05

    # System
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    deepspeed_config: Optional[str] = None
    seed: int = 42

    def __post_init__(self):
        if self.config_path:
            self._load_from_yaml(self.config_path)

    def _load_from_yaml(self, path: str):
        """Override fields from a YAML config file."""
        if yaml is None:
            raise ImportError("PyYAML is required to load config files. "
                              "Install with: pip install pyyaml")
        with open(path) as f:
            data = yaml.safe_load(f)

        if data is None:
            return

        for key, value in data.items():
            if hasattr(self, key):
                setattr(self, key, value)


def load_training_data(data_path: str, max_length: int = 2048):
    """
    Load a JSONL training dataset.

    Expected format (chat):
        {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

    Or instruction format:
        {"instruction": "...", "input": "...", "output": "..."}

    Returns a HuggingFace Dataset.
    """
    from datasets import load_dataset

    dataset = load_dataset("json", data_files=data_path, split="train")
    return dataset


def _build_lora_config(cfg: FinetuneConfig):
    """Build a PEFT LoRA configuration."""
    from peft import LoraConfig, TaskType

    target_modules = cfg.lora_target_modules
    if target_modules is None:
        # Default target modules for DeepSeek models
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    return LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )


def _build_bnb_config(cfg: FinetuneConfig):
    """Build a BitsAndBytes quantization config for QLoRA."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=cfg.qlora_bits == 4,
        load_in_8bit=cfg.qlora_bits == 8,
        bnb_4bit_compute_dtype=torch.bfloat16 if cfg.bf16 else torch.float16,
        bnb_4bit_use_double_quant=cfg.qlora_double_quant,
        bnb_4bit_quant_type=cfg.qlora_quant_type,
    )


def _format_messages(example, tokenizer):
    """Format a single example into a chat-template string."""
    if "messages" in example:
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
    elif "instruction" in example:
        messages = [{"role": "user", "content": example["instruction"]}]
        if example.get("input"):
            messages[0]["content"] += f"\n\n{example['input']}"
        messages.append({"role": "assistant", "content": example.get("output", "")})
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    else:
        # Raw text format
        text = example.get("text", "")
    return {"text": text}


def run_finetune(cfg: FinetuneConfig):
    """
    Run the full fine-tuning pipeline.

    Steps:
        1. Load tokenizer and model
        2. Apply quantization (QLoRA) if requested
        3. Apply LoRA adapters if requested
        4. Prepare dataset
        5. Train with Hugging Face Trainer
        6. Save model and adapters
    """
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
    )
    from peft import get_peft_model, prepare_model_for_kbit_training

    # 1. Load tokenizer
    print(f"Loading tokenizer for {cfg.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load model
    print(f"Loading model {cfg.model_name} ...")
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if cfg.method == "qlora":
        model_kwargs["quantization_config"] = _build_bnb_config(cfg)
    elif cfg.bf16:
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **model_kwargs)

    # 3. Apply LoRA / QLoRA
    if cfg.method in ("lora", "qlora"):
        if cfg.method == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=cfg.gradient_checkpointing
            )

        lora_config = _build_lora_config(cfg)
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    if cfg.gradient_checkpointing and cfg.method != "qlora":
        model.gradient_checkpointing_enable()

    # 4. Prepare dataset
    print(f"Loading training data from {cfg.data_path} ...")
    dataset = load_training_data(cfg.data_path, max_length=cfg.max_length)
    dataset = dataset.map(
        lambda x: _format_messages(x, tokenizer),
        remove_columns=dataset.column_names,
    )

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=cfg.max_length,
            padding="max_length",
        )

    dataset = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

    # Split for eval if needed
    eval_dataset = None
    if cfg.eval_data_path:
        eval_dataset = load_training_data(cfg.eval_data_path, max_length=cfg.max_length)
        eval_dataset = eval_dataset.map(
            lambda x: _format_messages(x, tokenizer),
            remove_columns=eval_dataset.column_names,
        )
        eval_dataset = eval_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    elif cfg.eval_ratio > 0:
        split = dataset.train_test_split(test_size=cfg.eval_ratio, seed=cfg.seed)
        dataset = split["train"]
        eval_dataset = split["test"]

    # 5. Training arguments
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=cfg.eval_steps if eval_dataset else None,
        save_total_limit=3,
        load_best_model_at_end=bool(eval_dataset),
        report_to="tensorboard",
        seed=cfg.seed,
        gradient_checkpointing=cfg.gradient_checkpointing,
        deepspeed=cfg.deepspeed_config,
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # 6. Train
    if cfg.resume_from:
        print(f"Resuming from checkpoint: {cfg.resume_from}")
        trainer.train(resume_from_checkpoint=cfg.resume_from)
    else:
        trainer.train()

    # 7. Save
    print(f"Saving model to {cfg.output_dir} ...")
    if cfg.method in ("lora", "qlora"):
        model.save_pretrained(cfg.output_dir)
    else:
        trainer.save_model(cfg.output_dir)

    tokenizer.save_pretrained(cfg.output_dir)

    print("Fine-tuning complete!")
    return cfg.output_dir
