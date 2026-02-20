"""
DeepSeek Toolkit CLI — Main command-line interface.

Usage:
    deepseek chat       Interactive chat with DeepSeek models
    deepseek finetune   Fine-tune a model on custom data
    deepseek eval       Run evaluation benchmarks
    deepseek serve      Serve a model locally
    deepseek convert    Convert model formats
    deepseek bench      Benchmark inference performance
    deepseek data       Data preparation utilities
"""

import click
import sys
import json
import os
from pathlib import Path

from deepseek_toolkit import __version__


@click.group()
@click.version_option(version=__version__, prog_name="deepseek-toolkit")
def cli():
    """DeepSeek Toolkit — The Swiss Army Knife for DeepSeek models."""
    pass


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--model", default="deepseek-chat", help="Model name or HuggingFace ID.")
@click.option("--api-key", envvar="DEEPSEEK_API_KEY", help="DeepSeek API key.")
@click.option("--base-url", default="https://api.deepseek.com", help="API base URL.")
@click.option("--local", is_flag=True, help="Use a local model instead of the API.")
@click.option("--stream/--no-stream", default=True, help="Enable streaming output.")
@click.option("--temperature", default=0.7, type=float, help="Sampling temperature.")
@click.option("--max-tokens", default=2048, type=int, help="Maximum generation tokens.")
@click.option("--system", default=None, help="System prompt.")
def chat(model, api_key, base_url, local, stream, temperature, max_tokens, system):
    """Interactive chat with a DeepSeek model."""
    if local:
        _chat_local(model, temperature, max_tokens, system)
    else:
        _chat_api(model, api_key, base_url, stream, temperature, max_tokens, system)


def _chat_api(model, api_key, base_url, stream, temperature, max_tokens, system):
    """Chat loop using the DeepSeek API."""
    from deepseek_toolkit.client import DeepSeekClient

    if not api_key:
        click.echo("Error: DEEPSEEK_API_KEY is not set. "
                    "Pass --api-key or export DEEPSEEK_API_KEY.", err=True)
        sys.exit(1)

    client = DeepSeekClient(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    messages = []
    if system:
        messages.append({"role": "system", "content": system})

    click.echo(f"DeepSeek Toolkit v{__version__} — chatting with {model}")
    click.echo("Type 'exit' or Ctrl-C to quit.\n")

    while True:
        try:
            user_input = click.prompt("You", prompt_suffix="> ")
        except (EOFError, KeyboardInterrupt):
            click.echo("\nBye!")
            break

        if user_input.strip().lower() in ("exit", "quit"):
            click.echo("Bye!")
            break

        messages.append({"role": "user", "content": user_input})

        if stream:
            click.echo("Assistant> ", nl=False)
            full_response = ""
            for chunk in client.chat(messages, stream=True):
                click.echo(chunk, nl=False)
                full_response += chunk
            click.echo()
            messages.append({"role": "assistant", "content": full_response})
        else:
            response = client.chat(messages, stream=False)
            click.echo(f"Assistant> {response}")
            messages.append({"role": "assistant", "content": response})


def _chat_local(model, temperature, max_tokens, system):
    """Chat loop using a local model via transformers."""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
    except ImportError:
        click.echo("Error: transformers and torch are required for local chat. "
                    "Install with: pip install deepseek-toolkit[finetune]", err=True)
        sys.exit(1)

    click.echo(f"Loading model {model} ...")
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    model_obj = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    messages = []
    if system:
        messages.append({"role": "system", "content": system})

    click.echo(f"DeepSeek Toolkit v{__version__} — local chat with {model}")
    click.echo("Type 'exit' or Ctrl-C to quit.\n")

    while True:
        try:
            user_input = click.prompt("You", prompt_suffix="> ")
        except (EOFError, KeyboardInterrupt):
            click.echo("\nBye!")
            break

        if user_input.strip().lower() in ("exit", "quit"):
            click.echo("Bye!")
            break

        messages.append({"role": "user", "content": user_input})

        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(model_obj.device)

        with torch.no_grad():
            outputs = model_obj.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        click.echo(f"Assistant> {response}")
        messages.append({"role": "assistant", "content": response})


# ---------------------------------------------------------------------------
# finetune
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--data", required=True, type=click.Path(exists=True), help="Training data (JSONL).")
@click.option("--model", default="deepseek-ai/DeepSeek-V2.5", help="Base model to fine-tune.")
@click.option("--method", type=click.Choice(["lora", "qlora", "full"]), default="lora",
              help="Fine-tuning method.")
@click.option("--output", default="./output", help="Output directory for the fine-tuned model.")
@click.option("--config", default=None, type=click.Path(exists=True), help="YAML config file.")
@click.option("--resume", default=None, help="Resume from checkpoint directory.")
@click.option("--epochs", default=3, type=int, help="Number of training epochs.")
@click.option("--batch-size", default=4, type=int, help="Training batch size.")
@click.option("--lr", default=2e-4, type=float, help="Learning rate.")
@click.option("--lora-rank", default=64, type=int, help="LoRA rank (r).")
@click.option("--lora-alpha", default=128, type=int, help="LoRA alpha.")
@click.option("--max-length", default=2048, type=int, help="Maximum sequence length.")
@click.option("--gradient-accumulation", default=4, type=int, help="Gradient accumulation steps.")
@click.option("--save-steps", default=100, type=int, help="Save checkpoint every N steps.")
@click.option("--eval-data", default=None, type=click.Path(exists=True), help="Eval data (JSONL).")
def finetune(data, model, method, output, config, resume, epochs, batch_size,
             lr, lora_rank, lora_alpha, max_length, gradient_accumulation,
             save_steps, eval_data):
    """Fine-tune a DeepSeek model on custom data."""
    from deepseek_toolkit.finetune import run_finetune, FinetuneConfig

    cfg = FinetuneConfig(
        data_path=data,
        model_name=model,
        method=method,
        output_dir=output,
        config_path=config,
        resume_from=resume,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        max_length=max_length,
        gradient_accumulation_steps=gradient_accumulation,
        save_steps=save_steps,
        eval_data_path=eval_data,
    )

    click.echo(f"Starting {method.upper()} fine-tuning on {model}")
    click.echo(f"  Data: {data}")
    click.echo(f"  Output: {output}")
    click.echo(f"  Epochs: {epochs}, Batch size: {batch_size}, LR: {lr}")
    if method in ("lora", "qlora"):
        click.echo(f"  LoRA rank: {lora_rank}, alpha: {lora_alpha}")

    run_finetune(cfg)
    click.echo(f"\nFine-tuning complete! Model saved to {output}")


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------
@cli.command("eval")
@click.option("--model", required=True, help="Model name/path or API model name.")
@click.option("--model2", default=None, help="Second model for comparison.")
@click.option("--benchmark", type=click.Choice(["mmlu", "humaneval", "gsm8k", "custom"]),
              default="mmlu", help="Benchmark to run.")
@click.option("--data", default=None, type=click.Path(exists=True),
              help="Custom evaluation data (JSONL). Required for --benchmark custom.")
@click.option("--api", is_flag=True, help="Use API instead of local model.")
@click.option("--api-key", envvar="DEEPSEEK_API_KEY", help="API key for API-based eval.")
@click.option("--base-url", default="https://api.deepseek.com", help="API base URL.")
@click.option("--output", default=None, help="Save results to file.")
@click.option("--num-samples", default=None, type=int, help="Limit number of eval samples.")
@click.option("--num-workers", default=4, type=int, help="Number of parallel workers.")
def eval_cmd(model, model2, benchmark, data, api, api_key, base_url, output,
             num_samples, num_workers):
    """Run evaluation benchmarks on DeepSeek models."""
    from deepseek_toolkit.eval import run_evaluation, EvalConfig

    if benchmark == "custom" and data is None:
        click.echo("Error: --data is required for custom benchmarks.", err=True)
        sys.exit(1)

    cfg = EvalConfig(
        model_name=model,
        model2_name=model2,
        benchmark=benchmark,
        data_path=data,
        use_api=api,
        api_key=api_key,
        base_url=base_url,
        output_path=output,
        num_samples=num_samples,
        num_workers=num_workers,
    )

    click.echo(f"Running {benchmark.upper()} evaluation on {model}")
    if model2:
        click.echo(f"  Comparing with: {model2}")

    results = run_evaluation(cfg)

    click.echo("\n--- Results ---")
    click.echo(json.dumps(results, indent=2))

    if output:
        Path(output).write_text(json.dumps(results, indent=2))
        click.echo(f"\nResults saved to {output}")


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--model", required=True, help="Model name or HuggingFace ID.")
@click.option("--backend", type=click.Choice(["vllm", "transformers", "llamacpp"]),
              default="vllm", help="Serving backend.")
@click.option("--quantize", type=click.Choice(["none", "int4", "int8", "awq", "gptq"]),
              default="none", help="Quantization method.")
@click.option("--port", default=8000, type=int, help="Port to serve on.")
@click.option("--host", default="0.0.0.0", help="Host to bind to.")
@click.option("--config", default=None, type=click.Path(exists=True), help="Serving config YAML.")
@click.option("--max-model-len", default=4096, type=int, help="Maximum model context length.")
@click.option("--gpu-memory-utilization", default=0.9, type=float, help="GPU memory utilization.")
@click.option("--tensor-parallel", default=1, type=int, help="Number of tensor parallel GPUs.")
def serve(model, backend, quantize, port, host, config, max_model_len,
          gpu_memory_utilization, tensor_parallel):
    """Serve a DeepSeek model locally with optional quantization."""
    from deepseek_toolkit.serve import start_server, ServeConfig

    cfg = ServeConfig(
        model_name=model,
        backend=backend,
        quantize=quantize,
        port=port,
        host=host,
        config_path=config,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel,
    )

    click.echo(f"Starting {backend} server for {model}")
    click.echo(f"  Quantization: {quantize}")
    click.echo(f"  Endpoint: http://{host}:{port}")

    start_server(cfg)


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--model", required=True, help="Model name/path to convert.")
@click.option("--format", "output_format", required=True,
              type=click.Choice(["gguf", "awq", "gptq"]), help="Target format.")
@click.option("--output", default=None, help="Output path.")
@click.option("--quantize", default=None,
              help="Quantization type (e.g., q4_k_m for GGUF, w4 for AWQ).")
def convert(model, output_format, output, quantize):
    """Convert a model to a different format."""
    from deepseek_toolkit.quantize import convert_model

    if output is None:
        output = f"{Path(model).name}-{output_format}"
        if quantize:
            output += f"-{quantize}"

    click.echo(f"Converting {model} to {output_format}")
    if quantize:
        click.echo(f"  Quantization: {quantize}")
    click.echo(f"  Output: {output}")

    convert_model(model, output_format, output, quantize)
    click.echo(f"\nConversion complete! Output: {output}")


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--model", required=True, help="Model name or path.")
@click.option("--api", is_flag=True, help="Benchmark API instead of local model.")
@click.option("--api-key", envvar="DEEPSEEK_API_KEY", help="API key for API benchmarking.")
@click.option("--base-url", default="https://api.deepseek.com", help="API base URL.")
@click.option("--batch-sizes", default="1,4,8", help="Comma-separated batch sizes to test.")
@click.option("--input-len", default=512, type=int, help="Input sequence length.")
@click.option("--output-len", default=256, type=int, help="Output sequence length.")
@click.option("--num-requests", default=100, type=int, help="Number of requests for API bench.")
@click.option("--concurrent", default=1, type=int, help="Number of concurrent requests (API).")
@click.option("--warmup", default=3, type=int, help="Number of warmup iterations.")
def bench(model, api, api_key, base_url, batch_sizes, input_len, output_len,
          num_requests, concurrent, warmup):
    """Benchmark inference speed and throughput."""
    batch_sizes_list = [int(x.strip()) for x in batch_sizes.split(",")]

    click.echo(f"Benchmarking {model}")
    click.echo(f"  Mode: {'API' if api else 'Local'}")
    click.echo(f"  Input length: {input_len}, Output length: {output_len}")

    if api:
        _bench_api(model, api_key, base_url, num_requests, concurrent,
                   input_len, output_len)
    else:
        _bench_local(model, batch_sizes_list, input_len, output_len, warmup)


def _bench_api(model, api_key, base_url, num_requests, concurrent,
               input_len, output_len):
    """Benchmark API throughput."""
    import time
    import concurrent.futures
    from deepseek_toolkit.client import DeepSeekClient

    if not api_key:
        click.echo("Error: DEEPSEEK_API_KEY is not set.", err=True)
        sys.exit(1)

    client = DeepSeekClient(api_key=api_key, base_url=base_url, model=model)
    prompt = "Repeat the following text: " + "hello " * (input_len // 6)

    click.echo(f"  Concurrent requests: {concurrent}")
    click.echo(f"  Total requests: {num_requests}")
    click.echo()

    start_time = time.time()
    total_tokens = 0
    completed = 0
    errors = 0

    def single_request():
        nonlocal total_tokens, errors
        try:
            response = client.chat(
                [{"role": "user", "content": prompt}],
                stream=False,
                max_tokens=output_len,
            )
            return len(response.split())
        except Exception as e:
            errors += 1
            return 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent) as executor:
        futures = [executor.submit(single_request) for _ in range(num_requests)]
        for future in concurrent.futures.as_completed(futures):
            word_count = future.result()
            total_tokens += word_count
            completed += 1
            if completed % 10 == 0:
                click.echo(f"  Progress: {completed}/{num_requests}")

    elapsed = time.time() - start_time

    click.echo("\n--- API Benchmark Results ---")
    click.echo(f"  Total requests:  {num_requests}")
    click.echo(f"  Errors:          {errors}")
    click.echo(f"  Total time:      {elapsed:.2f}s")
    click.echo(f"  Requests/sec:    {num_requests / elapsed:.2f}")
    click.echo(f"  Avg latency:     {elapsed / num_requests * 1000:.1f}ms")


def _bench_local(model, batch_sizes, input_len, output_len, warmup):
    """Benchmark local model inference."""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError:
        click.echo("Error: transformers and torch required. "
                    "Install with: pip install deepseek-toolkit[finetune]", err=True)
        sys.exit(1)

    import time

    click.echo(f"  Loading model {model} ...")
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    model_obj = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    dummy_text = "Hello world " * (input_len // 2)

    for batch_size in batch_sizes:
        click.echo(f"\n  Batch size: {batch_size}")

        inputs = tokenizer(
            [dummy_text] * batch_size,
            return_tensors="pt",
            max_length=input_len,
            truncation=True,
            padding=True,
        ).to(model_obj.device)

        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                model_obj.generate(**inputs, max_new_tokens=16)

        # Benchmark
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.time()

        with torch.no_grad():
            outputs = model_obj.generate(**inputs, max_new_tokens=output_len)

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        elapsed = time.time() - start

        total_new_tokens = sum(
            len(o) - inputs["input_ids"].shape[1] for o in outputs
        )
        tokens_per_sec = total_new_tokens / elapsed

        click.echo(f"    Time:          {elapsed:.3f}s")
        click.echo(f"    Tokens:        {total_new_tokens}")
        click.echo(f"    Tokens/sec:    {tokens_per_sec:.1f}")
        click.echo(f"    Per-sample:    {tokens_per_sec / batch_size:.1f} tok/s")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
@cli.group()
def data():
    """Data preparation utilities."""
    pass


@data.command("convert")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True),
              help="Input file (CSV, JSON, JSONL, Parquet).")
@click.option("--output", "output_path", required=True, help="Output JSONL file.")
@click.option("--format", "fmt", type=click.Choice(["chat", "instruction", "raw"]),
              default="chat", help="Target format.")
@click.option("--system", default=None, help="System prompt to prepend.")
@click.option("--input-col", default="input", help="Column name for input text.")
@click.option("--output-col", default="output", help="Column name for output text.")
@click.option("--instruction-col", default="instruction", help="Column for instruction text.")
def data_convert(input_path, output_path, fmt, system, input_col, output_col,
                 instruction_col):
    """Convert datasets to training format."""
    from deepseek_toolkit.data import convert_dataset

    click.echo(f"Converting {input_path} -> {output_path} (format: {fmt})")
    stats = convert_dataset(
        input_path=input_path,
        output_path=output_path,
        output_format=fmt,
        system_prompt=system,
        input_col=input_col,
        output_col=output_col,
        instruction_col=instruction_col,
    )
    click.echo(f"Done! {stats['num_samples']} samples written.")


@data.command("validate")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True),
              help="JSONL file to validate.")
@click.option("--max-length", default=None, type=int,
              help="Flag samples exceeding this token length.")
def data_validate(input_path, max_length):
    """Validate training data format and quality."""
    from deepseek_toolkit.data import validate_dataset

    click.echo(f"Validating {input_path} ...")
    report = validate_dataset(input_path, max_length=max_length)

    click.echo(f"\n  Total samples:   {report['total']}")
    click.echo(f"  Valid samples:   {report['valid']}")
    click.echo(f"  Invalid samples: {report['invalid']}")
    if report["errors"]:
        click.echo("\n  Errors:")
        for err in report["errors"][:20]:
            click.echo(f"    Line {err['line']}: {err['message']}")
        if len(report["errors"]) > 20:
            click.echo(f"    ... and {len(report['errors']) - 20} more errors")


@data.command("split")
@click.option("--input", "input_path", required=True, type=click.Path(exists=True),
              help="JSONL file to split.")
@click.option("--train-ratio", default=0.9, type=float, help="Fraction for training set.")
@click.option("--seed", default=42, type=int, help="Random seed for shuffling.")
@click.option("--output-dir", default=None, help="Output directory (default: same as input).")
def data_split(input_path, train_ratio, seed, output_dir):
    """Split a dataset into train and eval sets."""
    from deepseek_toolkit.data import split_dataset

    click.echo(f"Splitting {input_path} (train ratio: {train_ratio})")
    result = split_dataset(input_path, train_ratio=train_ratio, seed=seed,
                           output_dir=output_dir)
    click.echo(f"  Train: {result['train_path']} ({result['train_count']} samples)")
    click.echo(f"  Eval:  {result['eval_path']} ({result['eval_count']} samples)")


def main():
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
