"""
Canonical evaluated-JSON builder, matching the v2.3.1 schema while keeping
the legacy aliases used by older analysis scripts.

The output dict has *both* the v2.3.1 names and the older repo names so
any downstream tooling — `output/v2.3.1_final/...`-aware OR the older
`output/both/...`-aware — loads it cleanly.

  v2.3.1 names    | legacy alias     | description
  ----------------+------------------+-------------------------------
  benchmark       | dataset_name     | dataset key, e.g. "gsm8k"
  mode            | data_type        | "text" / "image" / "mixed"
  results         | predictions      | per-sample list (same data)
  correct         | correct_predictions
  parsed_response | prediction       | per-record extracted answer
  idx             | sample_idx       | per-record index

Per-record fields:
  sample_idx, idx
  question
  choices (MCQ only)
  ground_truth
  prediction, parsed_response
  raw_response
  is_correct
  lenient_correct, strict_correct (HumanEval only; equal to is_correct
                                    when only one judgement is run)
  task_id (HumanEval only)
  metadata: {subject?, difficulty?, full_solution?, answer_type?,
             question_type?, source?, had_image?, ...}
  dataset_name (legacy field, sometimes per-record subject id for MMLU)
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional


def make_record(*, sample_idx: int, question: str, ground_truth: Any,
                parsed_response: str, raw_response: str, is_correct: bool,
                metadata: Optional[Dict[str, Any]] = None,
                choices: Optional[List[str]] = None,
                task_id: Optional[str] = None,
                lenient_correct: Optional[bool] = None,
                strict_correct: Optional[bool] = None,
                dataset_name: Optional[str] = None,
                finish_reason: Optional[str] = None) -> Dict[str, Any]:
    """Build one v2.3.1-superset prediction record.

    Includes ALL field names observed across v2.3.1_final/ benchmarks:
      - parsed_response (GSM8K v2.3.1) AND predicted (MMLU v2.3.1) AND prediction (legacy)
      - raw_response (GSM8K v2.3.1) AND response (MMLU v2.3.1)
      - is_correct (GSM8K v2.3.1) AND correct (MMLU v2.3.1)
      - sample_idx (legacy) AND idx (v2.3.1)
    """
    rec: Dict[str, Any] = {
        "sample_idx": sample_idx,
        "idx": sample_idx,                     # v2.3.1 alias
        "question": question,
        "ground_truth": ground_truth,
        "prediction": parsed_response,         # legacy
        "parsed_response": parsed_response,    # GSM8K v2.3.1
        "predicted": parsed_response,          # MMLU v2.3.1
        "raw_response": raw_response,
        "response": raw_response,              # MMLU v2.3.1
        "is_correct": is_correct,
        "correct": is_correct,                 # MMLU v2.3.1
        "metadata": metadata or {},
    }
    if choices is not None:
        rec["choices"] = choices
    if task_id is not None:
        rec["task_id"] = task_id
    if lenient_correct is not None or strict_correct is not None:
        # HumanEval may run two judgements; default to is_correct if not
        # explicitly provided, so analysis tools see both keys.
        rec["lenient_correct"] = lenient_correct if lenient_correct is not None else is_correct
        rec["strict_correct"]  = strict_correct  if strict_correct  is not None else is_correct
    if dataset_name is not None:
        rec["dataset_name"] = dataset_name
    # Truncation flag — true if generation hit max_tokens AND the response
    # has no closed <answer> tag, i.e. CoT didn't finish.
    if finish_reason is not None:
        rec["finish_reason"] = finish_reason
        truncated = (finish_reason == "length") and "</answer>" not in (raw_response or "")
        rec["truncated"] = truncated
        meta = rec["metadata"]
        meta["finish_reason"] = finish_reason
        meta["truncated"] = truncated
    return rec


def make_evaluated(*, benchmark: str, mode: str, model_name: str,
                   model_alias: Optional[str] = None,
                   temperature: float = 0.0, max_tokens: int = 512,
                   eval_mode: str = "strict",
                   records: List[Dict[str, Any]],
                   per_subject: Optional[Dict[str, Dict[str, int]]] = None,
                   per_category: Optional[Dict[str, Dict[str, int]]] = None,
                   extra_top: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the top-level evaluated dict.

    `records` is a list of dicts produced by `make_record`.
    `per_subject` / `per_category` are the inner dicts shaped like
       {key: {"correct": N, "total": M}}; we emit them under both
       v2.3.1 (`category_results`) and legacy (`per_subject` / `per_category`)
       keys when provided.
    """
    n = len(records)
    correct = sum(1 for r in records if r["is_correct"])
    accuracy = correct / max(n, 1)

    out: Dict[str, Any] = {
        # v2.3.1 top-level
        "benchmark": benchmark,
        "mode": mode,
        "model": model_alias or _alias_for(model_name),
        "model_name": model_name,
        "eval_mode": eval_mode,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "total_samples": n,
        "correct": correct,
        "accuracy": accuracy,
        "results": records,
        # Legacy aliases
        "dataset_name": benchmark,
        "data_type": mode,
        "predictions": records,
        "correct_predictions": correct,
    }
    if benchmark == "mmlu" and per_category is None:
        # MMLU v2.3.1 always emits this key (sometimes None when not computed).
        out["category_results"] = None
    if per_category is not None:
        out["category_results"] = {
            k: {"accuracy": v["correct"] / max(v["total"], 1),
                "correct": v["correct"], "total": v["total"]}
            for k, v in per_category.items()
        }
        out["per_category"] = out["category_results"]
    if per_subject is not None:
        out["per_subject"] = {
            k: {"accuracy": v["correct"] / max(v["total"], 1),
                "correct": v["correct"], "total": v["total"]}
            for k, v in per_subject.items()
        }
    if extra_top:
        out.update(extra_top)
    return out


def _alias_for(model_name: str) -> str:
    """Short alias matching v2.3.1 conventions (internlm, qwen3vl, ...)."""
    n = model_name.lower()
    if "internvl" in n:
        return "internlm"
    if "qwen3-vl" in n or "qwen3vl" in n:
        return "qwen3vl"
    if "qwen2.5-vl" in n or "qwen25" in n:
        return "qwen7b" if "7b" in n else "qwen32b" if "32b" in n else "qwen25vl"
    if "pixtral" in n:
        return "pixtral"
    if "gemma" in n:
        return "gemma"
    if "gpt-5" in n or "gpt5" in n:
        return "gpt52"
    return n.split("/")[-1].lower()
