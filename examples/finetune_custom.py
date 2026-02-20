"""
Fine-tuning example — Train a DeepSeek model on a custom dataset.

This example demonstrates:
1. Preparing a custom dataset
2. Running LoRA fine-tuning
3. Loading and testing the fine-tuned model

Usage:
    python examples/finetune_custom.py
"""

import json
import tempfile
from pathlib import Path


def create_sample_dataset(output_path: str, num_samples: int = 100):
    """Create a sample training dataset in chat format."""

    samples = [
        {
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Write a Python function to calculate fibonacci numbers."},
                {"role": "assistant", "content": (
                    "def fibonacci(n):\n"
                    "    if n <= 1:\n"
                    "        return n\n"
                    "    a, b = 0, 1\n"
                    "    for _ in range(2, n + 1):\n"
                    "        a, b = b, a + b\n"
                    "    return b"
                )},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Explain the difference between a list and a tuple in Python."},
                {"role": "assistant", "content": (
                    "Lists and tuples are both sequence types in Python, but they differ in key ways:\n\n"
                    "1. **Mutability**: Lists are mutable (can be modified after creation), "
                    "while tuples are immutable.\n"
                    "2. **Syntax**: Lists use square brackets `[]`, tuples use parentheses `()`.\n"
                    "3. **Performance**: Tuples are slightly faster due to immutability.\n"
                    "4. **Use cases**: Lists for collections that change; tuples for fixed data, "
                    "like dictionary keys or function return values."
                )},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Write a binary search function."},
                {"role": "assistant", "content": (
                    "def binary_search(arr, target):\n"
                    "    left, right = 0, len(arr) - 1\n"
                    "    while left <= right:\n"
                    "        mid = (left + right) // 2\n"
                    "        if arr[mid] == target:\n"
                    "            return mid\n"
                    "        elif arr[mid] < target:\n"
                    "            left = mid + 1\n"
                    "        else:\n"
                    "            right = mid - 1\n"
                    "    return -1"
                )},
            ]
        },
    ]

    with open(output_path, "w") as f:
        for i in range(num_samples):
            sample = samples[i % len(samples)]
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Created {num_samples} training samples at {output_path}")


def run_finetune_example():
    """Run a LoRA fine-tuning example."""
    from deepseek_toolkit.finetune import run_finetune, FinetuneConfig

    # Create a temporary dataset
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "train.jsonl"
        output_dir = Path(tmpdir) / "output"

        create_sample_dataset(str(data_path), num_samples=50)

        # Configure fine-tuning
        cfg = FinetuneConfig(
            data_path=str(data_path),
            model_name="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            method="lora",
            output_dir=str(output_dir),
            epochs=1,
            batch_size=2,
            learning_rate=2e-4,
            lora_rank=16,
            lora_alpha=32,
            max_length=1024,
            gradient_accumulation_steps=4,
            save_steps=25,
        )

        print("Starting LoRA fine-tuning ...")
        print(f"  Model:  {cfg.model_name}")
        print(f"  Data:   {cfg.data_path}")
        print(f"  Method: {cfg.method}")
        print(f"  Output: {cfg.output_dir}")
        print()

        # Run fine-tuning
        run_finetune(cfg)

        print(f"\nFine-tuning complete! Model saved to {output_dir}")
        print("\nTo use the fine-tuned model:")
        print(f"  deepseek chat --model {output_dir} --local")


def validate_data_example():
    """Example of validating and preparing training data."""
    from deepseek_toolkit.data import validate_dataset, convert_dataset, split_dataset

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create sample data
        data_path = Path(tmpdir) / "data.jsonl"
        create_sample_dataset(str(data_path), num_samples=100)

        # Validate
        print("=== Validating dataset ===")
        report = validate_dataset(str(data_path))
        print(f"  Total:   {report['total']}")
        print(f"  Valid:   {report['valid']}")
        print(f"  Invalid: {report['invalid']}")
        print()

        # Split
        print("=== Splitting dataset ===")
        result = split_dataset(str(data_path), train_ratio=0.9, output_dir=tmpdir)
        print(f"  Train: {result['train_count']} samples")
        print(f"  Eval:  {result['eval_count']} samples")


if __name__ == "__main__":
    import sys

    if "--validate-only" in sys.argv:
        validate_data_example()
    else:
        print("=" * 60)
        print("DeepSeek Toolkit — Fine-tuning Example")
        print("=" * 60)
        print()
        print("This example demonstrates LoRA fine-tuning on a sample dataset.")
        print("Requires GPU and the 'finetune' extras:")
        print("  pip install deepseek-toolkit[finetune]")
        print()

        if "--run" in sys.argv:
            run_finetune_example()
        else:
            print("To actually run fine-tuning, pass --run:")
            print("  python examples/finetune_custom.py --run")
            print()
            print("Running data validation example instead...")
            print()
            validate_data_example()
