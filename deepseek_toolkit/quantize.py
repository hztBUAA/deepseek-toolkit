"""
Quantization utilities — Convert models to GGUF, AWQ, GPTQ formats.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


def convert_model(
    model_path: str,
    output_format: str,
    output_path: str,
    quantize: Optional[str] = None,
):
    """
    Convert a model to a different format.

    Supported conversions:
        - gguf: Convert to GGUF format for llama.cpp
        - awq: Quantize with AWQ
        - gptq: Quantize with GPTQ

    Args:
        model_path: Path or HuggingFace ID of the source model.
        output_format: Target format (gguf, awq, gptq).
        output_path: Output directory or file path.
        quantize: Quantization type (e.g., q4_k_m for GGUF).
    """
    format_map = {
        "gguf": _convert_to_gguf,
        "awq": _convert_to_awq,
        "gptq": _convert_to_gptq,
    }

    convert_fn = format_map.get(output_format)
    if convert_fn is None:
        raise ValueError(f"Unknown format: {output_format}. Choose from: {list(format_map)}")

    convert_fn(model_path, output_path, quantize)


def _convert_to_gguf(model_path: str, output_path: str, quantize: Optional[str] = None):
    """
    Convert a model to GGUF format for use with llama.cpp.

    This requires llama.cpp's convert scripts to be available.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Step 1: Convert to GGUF (FP16)
    fp16_path = output_path / "model-f16.gguf"

    print(f"Converting {model_path} to GGUF (FP16) ...")

    # Try to find llama.cpp convert script
    convert_script = _find_llama_cpp_convert()
    if convert_script is None:
        raise RuntimeError(
            "Could not find llama.cpp convert script. Please install llama.cpp:\n"
            "  git clone https://github.com/ggerganov/llama.cpp\n"
            "  pip install llama-cpp-python\n\n"
            "Or set LLAMA_CPP_DIR environment variable."
        )

    cmd = [
        sys.executable, str(convert_script),
        model_path,
        "--outfile", str(fp16_path),
        "--outtype", "f16",
    ]
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"GGUF conversion failed:\n{result.stderr}")

    print(f"FP16 GGUF saved to {fp16_path}")

    # Step 2: Quantize if requested
    if quantize:
        quantized_path = output_path / f"model-{quantize}.gguf"
        _quantize_gguf(fp16_path, quantized_path, quantize)

        # Remove FP16 file to save space
        if quantized_path.exists() and fp16_path.exists():
            fp16_path.unlink()
            print(f"Removed intermediate FP16 file")

        print(f"Quantized GGUF saved to {quantized_path}")
    else:
        print(f"GGUF model saved to {fp16_path}")


def _find_llama_cpp_convert() -> Optional[Path]:
    """Find the llama.cpp convert script."""
    # Check environment variable
    llama_dir = os.environ.get("LLAMA_CPP_DIR")
    if llama_dir:
        convert_path = Path(llama_dir) / "convert_hf_to_gguf.py"
        if convert_path.exists():
            return convert_path

    # Check common locations
    for candidate in [
        Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
        Path("/opt/llama.cpp/convert_hf_to_gguf.py"),
        Path("./llama.cpp/convert_hf_to_gguf.py"),
    ]:
        if candidate.exists():
            return candidate

    # Check if installed as a package
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import llama_cpp; print(llama_cpp.__file__)"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            # llama-cpp-python is installed but doesn't include convert scripts
            pass
    except Exception:
        pass

    return None


def _quantize_gguf(input_path: Path, output_path: Path, quant_type: str):
    """Quantize a GGUF file using llama.cpp's quantize tool."""
    llama_dir = os.environ.get("LLAMA_CPP_DIR", str(Path.home() / "llama.cpp"))
    quantize_bin = Path(llama_dir) / "build" / "bin" / "llama-quantize"

    if not quantize_bin.exists():
        # Try alternative locations
        for candidate in [
            Path(llama_dir) / "llama-quantize",
            Path(llama_dir) / "quantize",
            shutil.which("llama-quantize"),
        ]:
            if candidate and Path(candidate).exists():
                quantize_bin = Path(candidate)
                break
        else:
            raise RuntimeError(
                "Could not find llama-quantize binary. "
                "Build llama.cpp first: cd llama.cpp && make llama-quantize"
            )

    cmd = [str(quantize_bin), str(input_path), str(output_path), quant_type]
    print(f"Quantizing: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"GGUF quantization failed:\n{result.stderr}")


def _convert_to_awq(model_path: str, output_path: str, quantize: Optional[str] = None):
    """
    Quantize a model using AWQ (Activation-aware Weight Quantization).

    Requires: pip install autoawq
    """
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError:
        raise ImportError("autoawq is required: pip install autoawq")

    print(f"Loading model {model_path} for AWQ quantization ...")
    model = AutoAWQForCausalLM.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # AWQ quantization config
    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }

    if quantize:
        if "w8" in quantize or "8bit" in quantize:
            quant_config["w_bit"] = 8

    print("Running AWQ quantization (this may take a while) ...")
    model.quantize(tokenizer, quant_config=quant_config)

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Saving quantized model to {output_path} ...")
    model.save_quantized(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    print(f"AWQ quantized model saved to {output_path}")


def _convert_to_gptq(model_path: str, output_path: str, quantize: Optional[str] = None):
    """
    Quantize a model using GPTQ.

    Requires: pip install auto-gptq optimum
    """
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, GPTQConfig
    except ImportError:
        raise ImportError(
            "auto-gptq and optimum are required: pip install auto-gptq optimum"
        )

    bits = 4
    if quantize:
        if "8" in quantize:
            bits = 8
        elif "3" in quantize:
            bits = 3

    print(f"Loading model {model_path} for GPTQ quantization ({bits}-bit) ...")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    gptq_config = GPTQConfig(
        bits=bits,
        dataset="c4",
        tokenizer=tokenizer,
        group_size=128,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=gptq_config,
        device_map="auto",
        trust_remote_code=True,
    )

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Saving GPTQ model to {output_path} ...")
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    print(f"GPTQ quantized model saved to {output_path}")


def estimate_model_size(
    parameters_billions: float,
    dtype: str = "fp16",
) -> dict:
    """
    Estimate model memory requirements.

    Args:
        parameters_billions: Number of parameters in billions.
        dtype: Data type (fp32, fp16, bf16, int8, int4).

    Returns:
        Dictionary with estimated memory in GB.
    """
    bytes_per_param = {
        "fp32": 4,
        "fp16": 2,
        "bf16": 2,
        "int8": 1,
        "int4": 0.5,
    }

    bpp = bytes_per_param.get(dtype, 2)
    model_size_gb = parameters_billions * bpp

    # Overhead: KV cache, activations, optimizer states
    inference_overhead = model_size_gb * 0.2
    training_overhead = model_size_gb * 3  # Optimizer states + gradients

    return {
        "model_size_gb": round(model_size_gb, 1),
        "inference_total_gb": round(model_size_gb + inference_overhead, 1),
        "training_total_gb": round(model_size_gb + training_overhead, 1),
        "dtype": dtype,
        "parameters_billions": parameters_billions,
    }
