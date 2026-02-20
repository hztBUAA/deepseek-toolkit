"""
Evaluation runner — MMLU, HumanEval, GSM8K, and custom benchmarks for DeepSeek models.
"""

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class EvalConfig:
    """Configuration for evaluation runs."""

    model_name: str = ""
    model2_name: Optional[str] = None
    benchmark: str = "mmlu"  # mmlu, humaneval, gsm8k, custom
    data_path: Optional[str] = None
    use_api: bool = False
    api_key: Optional[str] = None
    base_url: str = "https://api.deepseek.com"
    output_path: Optional[str] = None
    num_samples: Optional[int] = None
    num_workers: int = 4
    temperature: float = 0.0
    max_tokens: int = 1024


# ---------------------------------------------------------------------------
# MMLU Evaluation
# ---------------------------------------------------------------------------

MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology",
    "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies",
    "machine_learning", "management", "marketing",
    "medical_genetics", "miscellaneous", "moral_disputes",
    "moral_scenarios", "nutrition", "philosophy", "prehistory",
    "professional_accounting", "professional_law", "professional_medicine",
    "professional_psychology", "public_relations", "security_studies",
    "sociology", "us_foreign_policy", "virology", "world_religions",
]


def _format_mmlu_prompt(subject: str, question: str, choices: list[str]) -> str:
    """Format an MMLU question as a prompt."""
    prompt = f"The following is a multiple choice question about {subject.replace('_', ' ')}.\n\n"
    prompt += f"{question}\n"
    for i, choice in enumerate(choices):
        label = chr(ord("A") + i)
        prompt += f"{label}. {choice}\n"
    prompt += "\nAnswer with just the letter (A, B, C, or D):"
    return prompt


def _parse_mmlu_answer(response: str) -> str:
    """Extract the answer letter from a model response."""
    response = response.strip()
    # Try to find a single letter answer
    match = re.search(r"\b([A-D])\b", response)
    if match:
        return match.group(1)
    # Fallback: first character
    if response and response[0] in "ABCD":
        return response[0]
    return ""


def eval_mmlu(cfg: EvalConfig, model_fn) -> dict:
    """
    Evaluate on MMLU benchmark.

    Args:
        cfg: Evaluation configuration.
        model_fn: Callable that takes a prompt string and returns a response string.

    Returns:
        Dictionary with per-subject and overall accuracy.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("datasets package is required: pip install datasets")

    results = {}
    total_correct = 0
    total_count = 0

    subjects = MMLU_SUBJECTS
    if cfg.num_samples:
        # Limit subjects for quick testing
        subjects = subjects[:5]

    for subject in subjects:
        try:
            dataset = load_dataset("cais/mmlu", subject, split="test")
        except Exception:
            # Try the alternative MMLU source
            try:
                dataset = load_dataset("lukaemon/mmlu", subject, split="test")
            except Exception:
                print(f"  Skipping {subject}: dataset not available")
                continue

        if cfg.num_samples:
            dataset = dataset.select(range(min(cfg.num_samples, len(dataset))))

        correct = 0
        count = 0

        for sample in dataset:
            question = sample["question"]
            choices = [sample[f"choices"][i] for i in range(4)] if "choices" in sample else [
                sample.get("A", ""), sample.get("B", ""),
                sample.get("C", ""), sample.get("D", ""),
            ]
            answer_idx = sample.get("answer", 0)
            if isinstance(answer_idx, int):
                correct_answer = chr(ord("A") + answer_idx)
            else:
                correct_answer = str(answer_idx).strip().upper()

            prompt = _format_mmlu_prompt(subject, question, choices)
            response = model_fn(prompt)
            predicted = _parse_mmlu_answer(response)

            if predicted == correct_answer:
                correct += 1
            count += 1

        accuracy = correct / count if count > 0 else 0
        results[subject] = {"accuracy": accuracy, "correct": correct, "total": count}
        total_correct += correct
        total_count += count
        print(f"  {subject}: {accuracy:.1%} ({correct}/{count})")

    overall = total_correct / total_count if total_count > 0 else 0
    results["overall"] = {
        "accuracy": overall,
        "correct": total_correct,
        "total": total_count,
    }

    return {"benchmark": "mmlu", "results": results}


# ---------------------------------------------------------------------------
# HumanEval Evaluation
# ---------------------------------------------------------------------------

def eval_humaneval(cfg: EvalConfig, model_fn) -> dict:
    """
    Evaluate on HumanEval benchmark (code generation).

    Args:
        cfg: Evaluation configuration.
        model_fn: Callable that takes a prompt string and returns a response string.

    Returns:
        Dictionary with pass@1 results.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("datasets package is required: pip install datasets")

    dataset = load_dataset("openai/openai_humaneval", split="test")

    if cfg.num_samples:
        dataset = dataset.select(range(min(cfg.num_samples, len(dataset))))

    passed = 0
    total = 0
    errors = []

    for sample in dataset:
        task_id = sample["task_id"]
        prompt = sample["prompt"]
        test_code = sample["test"]
        entry_point = sample["entry_point"]

        # Generate completion
        response = model_fn(
            f"Complete the following Python function. "
            f"Only output the function body, no explanation.\n\n{prompt}"
        )

        # Extract code from response
        code = _extract_code(response, prompt)
        full_code = prompt + code + "\n" + test_code + f"\ncheck({entry_point})"

        # Run the code
        try:
            exec_globals = {}
            exec(full_code, exec_globals)
            passed += 1
        except Exception as e:
            errors.append({"task_id": task_id, "error": str(e)})

        total += 1

    pass_at_1 = passed / total if total > 0 else 0

    return {
        "benchmark": "humaneval",
        "results": {
            "pass@1": pass_at_1,
            "passed": passed,
            "total": total,
            "errors": errors[:10],  # Keep first 10 errors for debugging
        },
    }


def _extract_code(response: str, prompt: str) -> str:
    """Extract function body from model response."""
    # Remove markdown code blocks if present
    if "```python" in response:
        match = re.search(r"```python\n(.*?)```", response, re.DOTALL)
        if match:
            response = match.group(1)
    elif "```" in response:
        match = re.search(r"```\n?(.*?)```", response, re.DOTALL)
        if match:
            response = match.group(1)

    # If the response includes the prompt, remove it
    if prompt.strip() in response:
        response = response.split(prompt.strip(), 1)[-1]

    return response


# ---------------------------------------------------------------------------
# GSM8K Evaluation
# ---------------------------------------------------------------------------

def eval_gsm8k(cfg: EvalConfig, model_fn) -> dict:
    """
    Evaluate on GSM8K benchmark (grade school math).

    Args:
        cfg: Evaluation configuration.
        model_fn: Callable that takes a prompt string and returns a response string.

    Returns:
        Dictionary with accuracy results.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("datasets package is required: pip install datasets")

    dataset = load_dataset("openai/gsm8k", "main", split="test")

    if cfg.num_samples:
        dataset = dataset.select(range(min(cfg.num_samples, len(dataset))))

    correct = 0
    total = 0

    for sample in dataset:
        question = sample["question"]
        answer_text = sample["answer"]

        # Extract the numeric answer from the ground truth
        gt_answer = _extract_number(answer_text.split("####")[-1])

        prompt = (
            f"Solve this math problem step by step, then give the final "
            f"numeric answer after ####.\n\n{question}"
        )
        response = model_fn(prompt)
        predicted = _extract_number(response.split("####")[-1] if "####" in response else response)

        if gt_answer is not None and predicted is not None and abs(gt_answer - predicted) < 1e-6:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0

    return {
        "benchmark": "gsm8k",
        "results": {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        },
    }


def _extract_number(text: str) -> Optional[float]:
    """Extract the last number from a string."""
    text = text.strip().replace(",", "")
    matches = re.findall(r"-?\d+\.?\d*", text)
    if matches:
        try:
            return float(matches[-1])
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Custom Evaluation
# ---------------------------------------------------------------------------

def eval_custom(cfg: EvalConfig, model_fn) -> dict:
    """
    Evaluate on a custom benchmark from a JSONL file.

    Expected format:
        {"prompt": "...", "expected": "...", "type": "exact|contains|regex"}

    Args:
        cfg: Evaluation configuration.
        model_fn: Callable that takes a prompt string and returns a response string.

    Returns:
        Dictionary with accuracy results.
    """
    if not cfg.data_path:
        raise ValueError("data_path is required for custom evaluation.")

    samples = []
    with open(cfg.data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    if cfg.num_samples:
        samples = samples[:cfg.num_samples]

    correct = 0
    total = 0

    for sample in samples:
        prompt = sample["prompt"]
        expected = sample.get("expected", "")
        match_type = sample.get("type", "contains")

        response = model_fn(prompt)

        if _check_match(response, expected, match_type):
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0

    return {
        "benchmark": "custom",
        "results": {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "data_path": cfg.data_path,
        },
    }


def _check_match(response: str, expected: str, match_type: str) -> bool:
    """Check if a response matches the expected answer."""
    response = response.strip()
    expected = expected.strip()

    if match_type == "exact":
        return response == expected
    elif match_type == "contains":
        return expected.lower() in response.lower()
    elif match_type == "regex":
        return bool(re.search(expected, response))
    else:
        return expected.lower() in response.lower()


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------

def _build_model_fn(cfg: EvalConfig):
    """Build a model inference function from the config."""
    if cfg.use_api:
        from deepseek_toolkit.client import DeepSeekClient

        client = DeepSeekClient(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model_name,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )

        def api_fn(prompt: str) -> str:
            return client.chat(prompt, stream=False)

        return api_fn
    else:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_name, trust_remote_code=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

        def local_fn(prompt: str) -> str:
            messages = [{"role": "user", "content": prompt}]
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=cfg.max_tokens,
                    temperature=cfg.temperature if cfg.temperature > 0 else None,
                    do_sample=cfg.temperature > 0,
                )
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            return tokenizer.decode(new_tokens, skip_special_tokens=True)

        return local_fn


def run_evaluation(cfg: EvalConfig) -> dict:
    """
    Run evaluation based on the configuration.

    Returns a dictionary with benchmark results.
    """
    model_fn = _build_model_fn(cfg)

    benchmark_map = {
        "mmlu": eval_mmlu,
        "humaneval": eval_humaneval,
        "gsm8k": eval_gsm8k,
        "custom": eval_custom,
    }

    eval_fn = benchmark_map.get(cfg.benchmark)
    if eval_fn is None:
        raise ValueError(f"Unknown benchmark: {cfg.benchmark}")

    start_time = time.time()
    results = eval_fn(cfg, model_fn)
    elapsed = time.time() - start_time

    results["model"] = cfg.model_name
    results["elapsed_seconds"] = round(elapsed, 2)

    # Run comparison model if provided
    if cfg.model2_name:
        print(f"\nEvaluating comparison model: {cfg.model2_name}")
        cfg2 = EvalConfig(
            model_name=cfg.model2_name,
            benchmark=cfg.benchmark,
            data_path=cfg.data_path,
            use_api=cfg.use_api,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            num_samples=cfg.num_samples,
            num_workers=cfg.num_workers,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )
        model2_fn = _build_model_fn(cfg2)
        results2 = eval_fn(cfg2, model2_fn)
        results["comparison"] = {
            "model": cfg.model2_name,
            "results": results2["results"],
        }

    return results
