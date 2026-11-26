"""
Shared helpers for InternVL3 LoRA evaluation scripts.

Provides:
  - load_internvl_with_lora: vLLM loader with auto-fallback. Tries
    enable_lora=True first; if vLLM rejects LoRA on InternVL3 in the
    installed version, merges the adapter via peft.merge_and_unload(),
    saves the merged weights to a tempdir, and reloads vLLM with the
    merged model.
  - build_text_messages / build_image_messages: standard chat-message
    constructors that vLLM's `LLM.chat()` API consumes natively for
    InternVL3 (no manual <IMG_CONTEXT> packing needed).
  - extract_letter / extract_numerical: answer extractors mirroring the
    Qwen eval scripts.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from typing import List, Dict, Any, Tuple

# ---------------------------------------------------------------------------
# vLLM loading
# ---------------------------------------------------------------------------

def _build_llm_kwargs(model: str, gpu_memory: float, max_model_len: int,
                      enable_lora: bool, max_lora_rank: int) -> Dict[str, Any]:
    kwargs = dict(
        model=model,
        max_model_len=max_model_len,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory,
        trust_remote_code=True,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1},
    )
    if enable_lora:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = max_lora_rank
    return kwargs


def load_internvl_with_lora(base_model: str, lora_path: str,
                             gpu_memory: float = 0.9,
                             max_model_len: int = 8192,
                             max_lora_rank: int = 64) -> Tuple[Any, Any]:
    """Load InternVL3 in vLLM with the LoRA adapter.

    Returns (llm, lora_request_or_none). If vLLM-LoRA + InternVL3 fails,
    falls back to merging the adapter and loading the merged model,
    in which case lora_request_or_none is None.
    """
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    try:
        print(f"[internvl3_eval_common] Trying vLLM with enable_lora=True...")
        llm = LLM(**_build_llm_kwargs(base_model, gpu_memory, max_model_len,
                                       enable_lora=True, max_lora_rank=max_lora_rank))
        return llm, LoRARequest("finetuned", 1, lora_path)
    except Exception as e:
        print(f"[internvl3_eval_common] vLLM rejected LoRA on InternVL3 "
              f"({type(e).__name__}: {e}). Falling back to merged-adapter load.")

    # Fallback: merge and reload.
    merged_dir = _merge_adapter(base_model, lora_path)
    print(f"[internvl3_eval_common] Loading merged model from {merged_dir}")
    llm = LLM(**_build_llm_kwargs(merged_dir, gpu_memory, max_model_len,
                                   enable_lora=False, max_lora_rank=max_lora_rank))
    return llm, None


def _merge_adapter(base_model: str, lora_path: str) -> str:
    import torch
    from transformers import AutoModel, AutoTokenizer
    from peft import PeftModel

    print(f"[internvl3_eval_common] Loading base model {base_model} for merge...")
    base = AutoModel.from_pretrained(
        base_model, torch_dtype=torch.bfloat16,
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    print(f"[internvl3_eval_common] Attaching adapter {lora_path}...")
    merged = PeftModel.from_pretrained(base, lora_path)
    merged = merged.merge_and_unload()

    out = tempfile.mkdtemp(prefix="internvl3_merged_")
    print(f"[internvl3_eval_common] Saving merged model to {out}")
    merged.save_pretrained(out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, use_fast=False)
    tok.save_pretrained(out)
    # Clean up GPU mem
    del base, merged
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return out


def cleanup_merged_dir(path: str) -> None:
    if path and path.startswith(tempfile.gettempdir()) and os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------------------
# Chat message builders (consumed by vLLM's LLM.chat)
# ---------------------------------------------------------------------------

def build_text_messages(text_prompt: str) -> List[Dict[str, Any]]:
    return [{"role": "user", "content": [{"type": "text", "text": text_prompt}]}]


def build_image_messages(image, instruction: str,
                         pure_image: bool = False) -> List[Dict[str, Any]]:
    """If pure_image=True, omit the user-side text instruction (paper's
    Pure Image protocol — model sees only the rendered image)."""
    if pure_image:
        return [{"role": "user", "content": [
            {"type": "image_pil", "image_pil": image},
        ]}]
    return [{"role": "user", "content": [
        {"type": "image_pil", "image_pil": image},
        {"type": "text", "text": instruction},
    ]}]


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_letter(text: str, max_letter: str = "D") -> str:
    """Extract A-D (default) or A-E from a model response."""
    if not text:
        return ""
    upper = max_letter.upper()
    pat_tag = rf"<answer>\s*([A-{upper}a-{upper.lower()}])\s*</answer>"
    m = re.search(pat_tag, text)
    if m:
        return m.group(1).upper()
    pat_loose = rf"<answer>\s*([A-{upper}a-{upper.lower()}])[.\s]"
    m = re.search(pat_loose, text)
    if m:
        return m.group(1).upper()
    pat_fb = rf"\b([A-{upper}])\b"
    m = re.search(pat_fb, text)
    if m:
        return m.group(1).upper()
    return ""


def extract_numerical(text: str) -> str:
    """Extract a numerical answer (mirrors evaluate_gsm8k_lora_vllm.py)."""
    if not text:
        return ""
    m = re.search(r"<answer>\s*([-+]?\d[\d,]*\.?\d*)\s*</answer>", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return ""
