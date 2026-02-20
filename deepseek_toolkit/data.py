"""
Data preparation utilities — convert, validate, and split datasets for fine-tuning.
"""

import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Optional


def convert_dataset(
    input_path: str,
    output_path: str,
    output_format: str = "chat",
    system_prompt: Optional[str] = None,
    input_col: str = "input",
    output_col: str = "output",
    instruction_col: str = "instruction",
) -> dict:
    """
    Convert a dataset from various formats to JSONL for fine-tuning.

    Supported input formats: CSV, JSON, JSONL, Parquet.

    Output formats:
        - chat: {"messages": [{"role": "...", "content": "..."}]}
        - instruction: {"instruction": "...", "input": "...", "output": "..."}
        - raw: {"text": "..."}

    Args:
        input_path: Path to the input file.
        output_path: Path for the output JSONL file.
        output_format: Target format (chat, instruction, raw).
        system_prompt: Optional system prompt to prepend.
        input_col: Column name for input text.
        output_col: Column name for output text.
        instruction_col: Column name for instruction text.

    Returns:
        Dictionary with conversion statistics.
    """
    records = _load_records(input_path)

    num_written = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            converted = _convert_record(
                record, output_format, system_prompt,
                input_col, output_col, instruction_col
            )
            if converted:
                f.write(json.dumps(converted, ensure_ascii=False) + "\n")
                num_written += 1

    return {
        "num_samples": num_written,
        "input_path": input_path,
        "output_path": output_path,
        "format": output_format,
    }


def _load_records(path: str) -> list[dict]:
    """Load records from a file (CSV, JSON, JSONL, Parquet)."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        records = []
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(dict(row))
        return records

    elif suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "data" in data:
            return data["data"]
        else:
            return [data]

    elif suffix == ".jsonl":
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    elif suffix == ".parquet":
        try:
            import pandas as pd
            df = pd.read_parquet(path)
            return df.to_dict("records")
        except ImportError:
            raise ImportError("pandas and pyarrow are required for Parquet files: "
                              "pip install pandas pyarrow")

    else:
        raise ValueError(f"Unsupported file format: {suffix}. "
                         "Use .csv, .json, .jsonl, or .parquet")


def _convert_record(
    record: dict,
    output_format: str,
    system_prompt: Optional[str],
    input_col: str,
    output_col: str,
    instruction_col: str,
) -> Optional[dict]:
    """Convert a single record to the target format."""
    # If the record already has the target format, pass it through
    if output_format == "chat" and "messages" in record:
        if system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + record["messages"]
            return {"messages": messages}
        return record

    if output_format == "instruction" and "instruction" in record:
        return record

    if output_format == "raw" and "text" in record:
        return record

    # Convert from tabular / instruction fields
    instruction = record.get(instruction_col, "")
    user_input = record.get(input_col, "")
    output_text = record.get(output_col, "")

    # Build user content
    if instruction and user_input:
        user_content = f"{instruction}\n\n{user_input}"
    elif instruction:
        user_content = instruction
    elif user_input:
        user_content = user_input
    else:
        # Try common alternatives
        user_content = record.get("question", record.get("prompt", ""))

    if not user_content:
        return None

    if not output_text:
        output_text = record.get("answer", record.get("response", ""))

    if output_format == "chat":
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})
        if output_text:
            messages.append({"role": "assistant", "content": output_text})
        return {"messages": messages}

    elif output_format == "instruction":
        return {
            "instruction": instruction or user_content,
            "input": user_input if instruction else "",
            "output": output_text,
        }

    elif output_format == "raw":
        if output_text:
            return {"text": f"{user_content}\n\n{output_text}"}
        else:
            return {"text": user_content}

    return None


def validate_dataset(
    input_path: str,
    max_length: Optional[int] = None,
) -> dict:
    """
    Validate a JSONL training dataset.

    Checks:
        - Valid JSON on each line
        - Required fields present (messages or instruction/output)
        - Non-empty content
        - Token length (approximate, if max_length is specified)

    Args:
        input_path: Path to the JSONL file.
        max_length: Optional maximum character length to flag.

    Returns:
        Validation report dictionary.
    """
    errors = []
    total = 0
    valid = 0
    format_counts = {"chat": 0, "instruction": 0, "raw": 0, "unknown": 0}

    with open(input_path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            total += 1
            line = line.strip()
            if not line:
                errors.append({"line": i, "message": "Empty line"})
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append({"line": i, "message": f"Invalid JSON: {e}"})
                continue

            if not isinstance(record, dict):
                errors.append({"line": i, "message": f"Expected dict, got {type(record).__name__}"})
                continue

            # Detect format and validate
            line_valid = True

            if "messages" in record:
                format_counts["chat"] += 1
                if not isinstance(record["messages"], list) or len(record["messages"]) == 0:
                    errors.append({"line": i, "message": "messages must be a non-empty list"})
                    line_valid = False
                else:
                    for j, msg in enumerate(record["messages"]):
                        if "role" not in msg or "content" not in msg:
                            errors.append({
                                "line": i,
                                "message": f"Message {j} missing 'role' or 'content'"
                            })
                            line_valid = False
                            break
                        if msg["role"] not in ("system", "user", "assistant"):
                            errors.append({
                                "line": i,
                                "message": f"Message {j} has invalid role: {msg['role']}"
                            })
                            line_valid = False
                            break

            elif "instruction" in record:
                format_counts["instruction"] += 1
                if not record.get("instruction", "").strip():
                    errors.append({"line": i, "message": "Empty instruction"})
                    line_valid = False
                if not record.get("output", "").strip():
                    errors.append({"line": i, "message": "Empty output"})
                    line_valid = False

            elif "text" in record:
                format_counts["raw"] += 1
                if not record.get("text", "").strip():
                    errors.append({"line": i, "message": "Empty text"})
                    line_valid = False

            else:
                format_counts["unknown"] += 1
                errors.append({
                    "line": i,
                    "message": "Unrecognized format: missing 'messages', 'instruction', or 'text'"
                })
                line_valid = False

            # Check length
            if max_length and line_valid:
                content_length = len(json.dumps(record))
                if content_length > max_length:
                    errors.append({
                        "line": i,
                        "message": f"Content length ({content_length}) exceeds max ({max_length})"
                    })
                    # Still count as valid but flagged
                    valid += 1
                    continue

            if line_valid:
                valid += 1

    return {
        "total": total,
        "valid": valid,
        "invalid": total - valid,
        "format_counts": format_counts,
        "errors": errors,
    }


def split_dataset(
    input_path: str,
    train_ratio: float = 0.9,
    seed: int = 42,
    output_dir: Optional[str] = None,
) -> dict:
    """
    Split a JSONL dataset into train and eval sets.

    Args:
        input_path: Path to the JSONL file.
        train_ratio: Fraction of data for training (0.0 to 1.0).
        seed: Random seed for shuffling.
        output_dir: Output directory (default: same as input file).

    Returns:
        Dictionary with paths and counts.
    """
    input_path = Path(input_path)
    if output_dir is None:
        output_dir = input_path.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    stem = input_path.stem
    train_path = output_dir / f"{stem}_train.jsonl"
    eval_path = output_dir / f"{stem}_eval.jsonl"

    # Load all lines
    with open(input_path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    # Shuffle and split
    random.seed(seed)
    random.shuffle(lines)

    split_idx = int(len(lines) * train_ratio)
    train_lines = lines[:split_idx]
    eval_lines = lines[split_idx:]

    with open(train_path, "w", encoding="utf-8") as f:
        f.writelines(train_lines)

    with open(eval_path, "w", encoding="utf-8") as f:
        f.writelines(eval_lines)

    return {
        "train_path": str(train_path),
        "train_count": len(train_lines),
        "eval_path": str(eval_path),
        "eval_count": len(eval_lines),
    }


def estimate_tokens(text: str) -> int:
    """
    Estimate the number of tokens in a string.

    Uses a rough heuristic: ~1.3 tokens per whitespace-separated word for
    English, ~1.5 for code, ~2.0 for Chinese.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    words = text.split()
    if not words:
        return 0

    # Detect if text is primarily Chinese
    chinese_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    if chinese_chars > len(text) * 0.3:
        return int(len(text) * 0.6)  # ~0.6 tokens per Chinese character

    # Detect code
    code_indicators = ["{", "}", "()", "def ", "class ", "import ", "//", "/*"]
    if any(ind in text for ind in code_indicators):
        return int(len(words) * 1.5)

    return int(len(words) * 1.3)
