"""Khối 2 — PhoGPT loading and generation (lazy, so the symbolic layer runs
without torch installed)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from .constants import FALLBACK_MODEL_NAME, MODEL_NAME


@dataclass
class ModelBundle:
    model: object
    tokenizer: object
    model_name: str
    device: str
    load_in_4bit: bool


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def load_model_and_tokenizer(
    model_name: str = MODEL_NAME,
    load_in_4bit: bool = True,
    device_map: str | None = "auto",
    dtype: str = "float16",
    allow_fallback: bool = True,
) -> ModelBundle:
    """Load PhoGPT-4B-Chat with SDPA attention and optional NF4 4-bit.

    Kaggle T4 (Turing) does not support FlashAttention-2, so ``sdpa`` is
    requested.  If the custom MPT code rejects the keyword, we retry without
    it (the model's own attention implementation remains valid).
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit(
            "torch/transformers are required for generation:\n"
            "  pip install -r requirements.txt"
        ) from exc

    if not cuda_available() and dtype in ("float16", "bfloat16"):
        # Half precision on CPU is slow / spotty; use float32 for a local
        # smoke test (real generation belongs on GPU anyway).
        dtype = "float32"
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict = {"trust_remote_code": True, "torch_dtype": torch_dtype}
    if device_map:
        kwargs["device_map"] = device_map

    use_4bit = load_in_4bit and cuda_available()
    if load_in_4bit and not use_4bit:
        print("[model] CUDA not available: loading in float32/float16 instead of 4-bit")

    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )

    last_error = None
    for attn in ("sdpa", None):
        attempt = dict(kwargs)
        if attn:
            attempt["attn_implementation"] = attn
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, **attempt)
            break
        except (ValueError, TypeError, KeyError, OSError, ImportError) as exc:
            last_error = exc
            model = None
    if model is None:
        if allow_fallback and model_name != FALLBACK_MODEL_NAME:
            print(f"[model] {model_name} failed ({last_error}); trying {FALLBACK_MODEL_NAME}")
            return load_model_and_tokenizer(
                FALLBACK_MODEL_NAME, load_in_4bit=load_in_4bit,
                device_map=device_map, dtype=dtype, allow_fallback=False,
            )
        raise RuntimeError(f"Could not load {model_name}: {last_error}")

    model.eval()
    try:
        device = str(next(model.parameters()).device)
    except Exception:
        device = "cuda" if cuda_available() else "cpu"
    return ModelBundle(model, tokenizer, model_name, device, use_4bit)


def encode_prompt(tokenizer, prompt: str):
    """Encode a prompt without special tokens (decoder-only continuation)."""
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False)


def model_input_device(model):
    try:
        return next(model.parameters()).device
    except Exception:
        import torch

        return torch.device("cpu")
