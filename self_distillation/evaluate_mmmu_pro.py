"""
MMMU-Pro evaluation supporting both 'standard (4 options)' and 'vision'
configs, base or LoRA, in v2.3.1-superset JSON schema.

Standard mode: question text with <image N> placeholders that get
substituted by actual PIL images (image_1..image_7). Tests
multimodal CoT reasoning over real visual content.

Vision mode: single rendered image containing question + options.
Tests visual text reading — closest to our self-distill target.

Usage:
    # Base (no LoRA)
    python evaluate_mmmu_pro.py --base_model Qwen/Qwen3-VL-8B-Instruct \
        --config "standard (4 options)" \
        --output_prefix ./results/mmmu_pro_qwen3vl_base_std

    # With LoRA
    python evaluate_mmmu_pro.py --base_model Qwen/Qwen3-VL-8B-Instruct \
        --lora_path ./adapters/qwen3vl_mmlu_lm_only \
        --config vision \
        --output_prefix ./results/mmmu_pro_qwen3vl_mmlutrain_vision
"""
import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import multiprocessing
if multiprocessing.get_start_method(allow_none=True) != "spawn":
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

import argparse
import ast
import json
import re
import time
from datasets import load_dataset
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from eval_output import make_record, make_evaluated
from mmmu_pro_scoring import CHOICE_LABELS, extract_letter, sample_max_letter


def build_standard_messages(sample):
    """Standard config: substitute <image N> placeholders with real images.

    No user-side prompt additions — we pass through only the dataset-native
    question text + dataset-native options. The model sees: question (with
    images interleaved at the placeholders) + the options text.
    """
    q = sample["question"]
    options = ast.literal_eval(sample["options"]) if isinstance(sample["options"], str) else sample["options"]
    images = []
    for i in range(1, 8):
        img = sample.get(f"image_{i}")
        if img is not None:
            images.append(img)

    content = []
    pos = 0
    for m in re.finditer(r"<image (\d+)>", q):
        text_chunk = q[pos:m.start()]
        if text_chunk:
            content.append({"type": "text", "text": text_chunk})
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(images):
            content.append({"type": "image_pil", "image_pil": images[idx]})
        pos = m.end()
    if pos < len(q):
        content.append({"type": "text", "text": q[pos:]})
    if not any(c.get("type") == "image_pil" for c in content) and images:
        content = [{"type": "image_pil", "image_pil": images[0]}] + content

    # Append dataset-native options text only (no instructions added).
    opts_text = "\n".join(
        f"{CHOICE_LABELS[i]}. {opt}" for i, opt in enumerate(options)
    )
    content.append({"type": "text", "text": "\n\nOptions:\n" + opts_text})
    return [{"role": "user", "content": content}]


def build_vision_messages(sample):
    """Vision config: image-only, no user-side text added."""
    return [{"role": "user", "content": [
        {"type": "image_pil", "image_pil": sample["image"]},
    ]}]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", required=True)
    p.add_argument("--lora_path", default=None,
                   help="If unset, runs base model (no adapter).")
    p.add_argument("--config", required=True,
                   choices=["standard (4 options)", "standard (10 options)", "vision"])
    p.add_argument("--output_prefix", required=True)
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument("--max_tokens", type=int, default=8192,
                   help="Cap completion length. 8192 needed to preserve correct "
                        "answers in the 4-8k token range (capping at 4096 would "
                        "drop ~100 correct samples per cell to 0%%).")
    p.add_argument("--gpu_memory", type=float, default=0.9)
    p.add_argument("--max_lora_rank", type=int, default=64)
    p.add_argument("--chunk_size", type=int, default=200,
                   help="Save partial JSON after every N samples; also enables resume.")
    args = p.parse_args()

    print(f"Loading MMMU-Pro {args.config!r}...")
    ds = load_dataset("MMMU/MMMU_Pro", args.config, split="test")
    if args.num_samples:
        ds = ds.select(range(min(args.num_samples, len(ds))))
    samples = [s for s in ds]
    n = len(samples)
    print(f"  {n} samples")

    is_vision = args.config == "vision"
    # Letter range is derived per sample from its own option count
    # (sample_max_letter) — the vision split is mostly 10-option and even
    # "standard (4 options)" contains items with 5-9 options, so a fixed
    # config-level range silently auto-fails samples whose answer lies
    # beyond it.

    out_file = f"{args.output_prefix}_evaluated.json"
    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    # Smart resume: keep records that finished cleanly (finish_reason=='stop'
    # AND not flagged truncated). Re-run any record whose CoT was cut by
    # max_tokens — those have garbage answers from fallback letter regex.
    done_records = {}
    if os.path.exists(out_file):
        try:
            prev = json.load(open(out_file))
            for r in prev.get("results") or prev.get("predictions") or []:
                sidx = r.get("sample_idx", r.get("idx"))
                if sidx is None:
                    continue
                fr = r.get("finish_reason") or r.get("metadata", {}).get("finish_reason")
                truncated = r.get("truncated") or r.get("metadata", {}).get("truncated")
                if fr == "length" or truncated:
                    # Skip — will re-run with current max_tokens.
                    continue
                done_records[sidx] = r
            print(f"  Resume: {len(done_records)} clean records found in {out_file}")
        except Exception as e:
            print(f"  WARNING: could not parse existing {out_file}: {e}")

    pending_idxs = [i for i in range(n) if i not in done_records]
    print(f"  Pending: {len(pending_idxs)}/{n} samples to process "
          f"(includes any previously-truncated samples to retry)")

    if not pending_idxs:
        print("  All samples already done. Recomputing accuracy from saved JSON.")
        records = [done_records[i] for i in range(n) if i in done_records]
        correct = sum(1 for r in records if r.get("is_correct"))
        print(f"  Accuracy: {correct/max(n,1):.1%} ({correct}/{n})")
        return

    print(f"\nLoading vLLM: {args.base_model}"
          + (f" + LoRA {args.lora_path}" if args.lora_path else " (base, no LoRA)"))
    # Throughput-tuned (preserving 8192 cap because samples that ramble
    # between 4-8k DO sometimes emit a correct answer — capping at 4096
    # would force ~100 correct samples to 0%):
    # - max_tokens=8192 (kept)
    # - max_model_len std=20480 fits prompts up to 12288 + 8192 completion.
    #   7-image worst case (~14k prompt) won't fit 12288; vllm errors out
    #   on those (rare).
    # - max_num_seqs std=6 / vision=16. KV budget at std: 6×20480×400KB =
    #   ~49 GB + 16 GB model = ~65 GB. Comfortable on 80GB H100.
    max_model_len = 20480 if not is_vision else 12288
    max_num_seqs = 6 if not is_vision else 16
    llm_kwargs = dict(
        model=args.base_model, max_model_len=max_model_len, dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory, trust_remote_code=True,
        enforce_eager=False,                      # was True — cudagraphs ~20-30% faster
        max_num_seqs=max_num_seqs,
        limit_mm_per_prompt={"image": 7 if not is_vision else 1},
    )
    if args.lora_path:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = args.max_lora_rank
    llm = LLM(**llm_kwargs)
    # Stop generation as soon as the model emits the closing answer tag.
    # 71% of samples on Qwen base std halt naturally with <answer>X</answer>;
    # this stop string makes that halt immediate (no extra tokens beyond the
    # tag). The remaining ramblers are bounded by max_tokens.
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens,
                        stop=["</answer>"], include_stop_str_in_output=True)
    chat_kwargs = {"sampling_params": sp}
    if args.lora_path:
        chat_kwargs["lora_request"] = LoRARequest("finetuned", 1, args.lora_path)

    def save_partial(records_list, elapsed_so_far):
        n_done = len(records_list)
        correct = sum(1 for r in records_list if r.get("is_correct"))
        evaluated = make_evaluated(
            benchmark="mmmu_pro_" + ("vision" if is_vision else "std4"),
            mode="image",
            model_name=args.base_model,
            temperature=0.0, max_tokens=args.max_tokens,
            eval_mode="strict",
            records=records_list,
            extra_top={
                "config": args.config,
                "lora_path": args.lora_path,
                "inference_time": elapsed_so_far,
                "n_done": n_done, "n_total": n,
                "partial": n_done < n,
            },
        )
        # Atomic-ish write: write to .tmp then rename.
        tmp = out_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(evaluated, f, indent=2)
        os.replace(tmp, out_file)
        return correct, n_done

    chunk_size = max(1, args.chunk_size)
    print(f"\nProcessing in chunks of {chunk_size}...")
    t_start = time.time()
    all_records = list(done_records.values())
    for chunk_start in range(0, len(pending_idxs), chunk_size):
        chunk_idxs = pending_idxs[chunk_start:chunk_start + chunk_size]
        chunk_msgs = []
        for i in chunk_idxs:
            s = samples[i]
            chunk_msgs.append(build_vision_messages(s) if is_vision else build_standard_messages(s))
        t0 = time.time()
        outputs = llm.chat(chunk_msgs, **chat_kwargs)
        elapsed_chunk = time.time() - t0

        for i_local, output in enumerate(outputs):
            i = chunk_idxs[i_local]
            response = output.outputs[0].text.strip()
            fr = getattr(output.outputs[0], "finish_reason", None)
            pred = extract_letter(
                response, max_letter=sample_max_letter(samples[i].get("options")))
            gt = samples[i]["answer"]
            ok = pred == gt
            options_for_record = ast.literal_eval(samples[i]["options"]) if isinstance(samples[i]["options"], str) else samples[i]["options"]
            if is_vision:
                md = {"id": samples[i]["id"], "subject": samples[i]["subject"],
                      "config": args.config, "had_image": True}
            else:
                md = {"id": samples[i]["id"], "subject": samples[i]["subject"],
                      "topic_difficulty": samples[i].get("topic_difficulty", ""),
                      "img_type": samples[i].get("img_type", ""),
                      "config": args.config, "had_image": True}
            all_records.append(make_record(
                sample_idx=i,
                question=samples[i].get("question") if not is_vision else samples[i]["id"],
                choices=options_for_record,
                ground_truth=gt,
                parsed_response=pred,
                raw_response=response,
                is_correct=ok,
                metadata=md,
                dataset_name="mmmu_pro_" + ("vision" if is_vision else "std4"),
                finish_reason=fr,
            ))
        elapsed_total = time.time() - t_start
        # Sort records by sample_idx so the saved JSON is ordered.
        all_records.sort(key=lambda r: r.get("sample_idx", r.get("idx", 0)))
        correct, n_done = save_partial(all_records, elapsed_total)
        print(f"  [{n_done}/{n}] chunk {chunk_size} in {elapsed_chunk:.1f}s, "
              f"accuracy so far: {correct/n_done*100:.2f}%")

    print(f"\n  Final accuracy: {correct/n*100:.2f}% ({correct}/{n})")
    print(f"  Saved {out_file}")


if __name__ == "__main__":
    main()
