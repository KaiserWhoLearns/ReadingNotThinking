#!/usr/bin/env python3
"""
Compute FLOPs for Qasper and SQuAD benchmarks in both image and text formats.

Qasper (image): Multi-page PDF rendered at 150 DPI (~1275x1650 per page),
    question rendered on top of first page. Avg 8 pages per paper.
Qasper (text): Question + full paper text. Avg ~5842 tokens.

SQuAD (image): Wikipedia screenshot with question rendered on top. Single image.
SQuAD (text): Question + context paragraph. Avg ~207 tokens.

Reuses architecture configs and FLOPs formulas from compute_flops_v3_local.py.
"""

import json
import os
import math
import numpy as np
from PIL import Image
import glob

from paths import ANALYSIS_DIR

# ── Model Architecture Configs (same as v3) ─────────────────────────────

MODEL_CONFIGS = {
    "qwen7b": {  # Qwen2.5-VL-7B-Instruct
        "L": 28, "d": 3584,
        "vit_L": 32, "vit_d": 1280,
        "spatial_merge": 4,  # spatial_merge_size=2 → 2²=4
    },
    "qwen32b": {  # Qwen2.5-VL-32B-Instruct
        "L": 64, "d": 5120,
        "vit_L": 32, "vit_d": 1280,
        "spatial_merge": 4,
    },
    "qwen3vl": {  # Qwen3-VL-8B-Instruct
        "L": 28, "d": 3584,
        "vit_L": 32, "vit_d": 1280,
        "spatial_merge": 4,
    },
    "pixtral": {  # Pixtral-12B-2409 — native resolution, no token merge
        "L": 40, "d": 5120,
        "vit_L": 24, "vit_d": 1024,
        "spatial_merge": 1,
    },
    "internlm": {  # InternVL3-8B
        "L": 28, "d": 3584,
        "vit_L": 24, "vit_d": 1024,
        "independent_tiles": True,
        "patches_per_tile": 1024,     # (448/14)² = 1024
        "llm_tokens_per_tile": 256,   # pixel_unshuffle → 256
    },
    "gemma": {  # Gemma-3-4B-IT — SigLIP vision encoder
        "L": 30, "d": 2048,
        "vit_L": 27, "vit_d": 1152,
        "spatial_merge": 16,  # 4096 patches → 256 tokens
    },
    "gpt52": {  # GPT-5.2 (estimated)
        "L": 96, "d": 12288,
        "vit_L": 48, "vit_d": 1664,
        "spatial_merge": 1,
    },
}

MODEL_NAMES = {
    "qwen7b": "Qwen2.5-VL-7B",
    "qwen32b": "Qwen2.5-VL-32B",
    "qwen3vl": "Qwen3-VL-8B",
    "pixtral": "Pixtral-12B",
    "internlm": "InternVL3-8B",
    "gemma": "Gemma3-4B",
    "gpt52": "GPT-5.2",
}

TEXT_OVERHEAD = 41  # prompt + special tokens for image-only mode


# ── Visual Token Computation ─────────────────────────────────────────────

def compute_visual_tokens(W, H, model):
    """Compute V_llm (visual tokens seen by LLM) for a given image size and model."""
    cfg = MODEL_CONFIGS[model]

    if model in ("qwen7b", "qwen32b"):
        # Qwen2.5-VL: patch=14, spatial_merge_size=2
        grid_h = math.ceil(H / 14)
        grid_w = math.ceil(W / 14)
        return math.ceil(grid_h / 2) * math.ceil(grid_w / 2)

    elif model == "qwen3vl":
        # Qwen3-VL: patch=16, spatial_merge_size=2
        grid_h = math.ceil(H / 16)
        grid_w = math.ceil(W / 16)
        return math.ceil(grid_h / 2) * math.ceil(grid_w / 2)

    elif model == "pixtral":
        # Pixtral: patch=16, native resolution, no merge
        return math.ceil(W / 16) * math.ceil(H / 16)

    elif model == "internlm":
        # InternVL3: dynamic tiling, 256 tokens per tile (including thumbnail)
        # Approximate: fit tiles of 448x448 to image
        tiles_w = max(1, round(W / 448))
        tiles_h = max(1, round(H / 448))
        # InternVL3 caps at 12 tiles + 1 thumbnail
        num_tiles = min(tiles_w * tiles_h, 12) + 1  # +1 for thumbnail
        return num_tiles * 256

    elif model == "gemma":
        # Gemma3: fixed 256 tokens per image regardless of size
        return 256

    elif model == "gpt52":
        # GPT-5.2: estimated 512 tokens per image
        return 512

    return 256  # fallback


def compute_vit_patches(W, H, model):
    """Compute number of ViT patches for vision encoder FLOPs."""
    cfg = MODEL_CONFIGS[model]

    if model in ("qwen7b", "qwen32b"):
        return math.ceil(H / 14) * math.ceil(W / 14)
    elif model == "qwen3vl":
        return math.ceil(H / 16) * math.ceil(W / 16)
    elif model == "pixtral":
        return math.ceil(W / 16) * math.ceil(H / 16)
    elif model == "internlm":
        tiles_w = max(1, round(W / 448))
        tiles_h = max(1, round(H / 448))
        num_tiles = min(tiles_w * tiles_h, 12) + 1
        return num_tiles  # each tile has 1024 patches, handled in flops_vision_encoder
    elif model == "gemma":
        return 4096  # SigLIP processes 4096 patches (896/14)²
    elif model == "gpt52":
        V_llm = 512
        return V_llm * 1  # spatial_merge=1
    return 256


# ── FLOPs Formulas (same as v3) ─────────────────────────────────────────

def flops_prefill(N, L, d):
    """Prefill FLOPs: L · (24·N·d² + 4·N²·d)"""
    return L * (24 * N * d**2 + 4 * N**2 * d)


def flops_decode(N_context, O, L, d):
    """Decode FLOPs with KV-cache (closed form)"""
    return O * L * 24 * d**2 + 4 * L * d * (O * N_context + O * (O - 1) // 2)


def flops_vision_encoder(V_llm, cfg):
    """Vision encoder FLOPs."""
    vit_L, vit_d = cfg["vit_L"], cfg["vit_d"]
    if cfg.get("independent_tiles"):
        patches_per_tile = cfg["patches_per_tile"]
        llm_tokens_per_tile = cfg["llm_tokens_per_tile"]
        num_tiles = V_llm // llm_tokens_per_tile
        return num_tiles * flops_prefill(patches_per_tile, vit_L, vit_d)
    else:
        spatial_merge = cfg.get("spatial_merge", 1)
        V_patches = V_llm * spatial_merge
        return flops_prefill(V_patches, vit_L, vit_d)


def flops_vision_encoder_multipage(V_per_page_list, cfg):
    """Vision encoder FLOPs for multiple pages (each processed independently)."""
    total = 0
    for V_page in V_per_page_list:
        total += flops_vision_encoder(V_page, cfg)
    return total


# ── Data Loading ─────────────────────────────────────────────────────────

DATA_DIR = os.environ.get("VSLM_SQUAD_QASPER_DIR", "data/squad_qasper")


def load_squad_stats():
    """Load SQuAD dataset stats: avg text tokens, avg image dimensions."""
    squad_path = os.path.join(DATA_DIR, "squad/squad_validation_subset_20contexts.json")
    with open(squad_path) as f:
        data = json.load(f)

    ctx_chars = []
    q_chars = []
    for art in data["data"]:
        for para in art["paragraphs"]:
            ctx_chars.append(len(para["context"]))
            for qa in para["qas"]:
                q_chars.append(len(qa["question"]))

    # Image dimensions (screenshots + question rendered on top)
    screenshot_dir = os.path.join(DATA_DIR, "squad/wikipedia_screenshots/")
    imgs = sorted(glob.glob(screenshot_dir + "*.png"))
    img_sizes = []
    for img_path in imgs:
        img = Image.open(img_path)
        w, h = img.size
        # Question rendered on top adds ~150px (font 38pt + padding)
        img_sizes.append((w, h + 150))

    return {
        "n_contexts": len(ctx_chars),
        "n_questions": len(q_chars),
        "avg_ctx_chars": np.mean(ctx_chars),
        "avg_q_chars": np.mean(q_chars),
        "avg_text_chars": np.mean(ctx_chars) + np.mean(q_chars),
        "img_sizes": img_sizes,  # (W, H) per context, with question height added
        "avg_img_w": np.mean([s[0] for s in img_sizes]),
        "avg_img_h": np.mean([s[1] for s in img_sizes]),
    }


def load_qasper_stats():
    """Load Qasper dataset stats: avg text tokens, PDF page counts, page dimensions."""
    qasper_path = os.path.join(DATA_DIR, "qasper/qasper_test.json")
    with open(qasper_path) as f:
        data = json.load(f)

    q_chars = []
    full_text_chars = []
    for pid, pdata in data.items():
        qs = pdata.get("qas", {}).get("question", [])
        for q in qs:
            q_chars.append(len(q))

        ft = pdata.get("full_text", {})
        sections = ft.get("section_name", [])
        paragraphs = ft.get("paragraphs", [])
        text = (pdata.get("title", "") or "") + "\n" + (pdata.get("abstract", "") or "") + "\n"
        for s, ps in zip(sections, paragraphs):
            text += (s or "") + "\n"
            if isinstance(ps, list):
                text += "\n".join(str(p) for p in ps) + "\n"
            else:
                text += str(ps) + "\n"
        full_text_chars.append(len(text))

    # PDF page counts
    pdf_dir = os.path.join(DATA_DIR, "qasper/pdfs/")
    import fitz
    pdfs = sorted(glob.glob(pdf_dir + "*.pdf"))
    page_counts = []
    page_widths = []
    page_heights = []
    mat = fitz.Matrix(150/72, 150/72)

    for pdf_path in pdfs:
        try:
            doc = fitz.open(pdf_path)
            n = min(len(doc), 10)  # capped at 10
            page_counts.append(n)
            # Get first page dimensions
            pix = doc[0].get_pixmap(matrix=mat)
            page_widths.append(pix.width)
            page_heights.append(pix.height)
            doc.close()
        except Exception:
            pass

    return {
        "n_papers": len(data),
        "n_questions": len(q_chars),
        "avg_q_chars": np.mean(q_chars),
        "avg_fulltext_chars": np.mean(full_text_chars),
        "avg_text_chars": np.mean(q_chars) + np.mean(full_text_chars),
        "avg_pages": np.mean(page_counts),
        "median_pages": np.median(page_counts),
        "avg_page_w": np.mean(page_widths),
        "avg_page_h": np.mean(page_heights),
        "page_counts": page_counts,
        "page_widths": page_widths,
        "page_heights": page_heights,
    }


# ── Main Computation ─────────────────────────────────────────────────────

def main():
    print("Loading dataset statistics...")
    squad = load_squad_stats()
    qasper = load_qasper_stats()

    print(f"\n{'='*80}")
    print("DATASET STATISTICS")
    print("="*80)
    print(f"\nSQuAD:")
    print(f"  Contexts: {squad['n_contexts']}, Questions: {squad['n_questions']}")
    print(f"  Avg context: {squad['avg_ctx_chars']:.0f} chars, Avg question: {squad['avg_q_chars']:.0f} chars")
    print(f"  Avg combined text: {squad['avg_text_chars']:.0f} chars")
    print(f"  Avg screenshot (with question): {squad['avg_img_w']:.0f}x{squad['avg_img_h']:.0f}")

    print(f"\nQasper:")
    print(f"  Papers: {qasper['n_papers']}, Questions: {qasper['n_questions']}")
    print(f"  Avg question: {qasper['avg_q_chars']:.0f} chars, Avg full text: {qasper['avg_fulltext_chars']:.0f} chars")
    print(f"  Avg combined text: {qasper['avg_text_chars']:.0f} chars")
    print(f"  Avg PDF pages (capped at 10): {qasper['avg_pages']:.2f}")
    print(f"  Avg page at 150 DPI: {qasper['avg_page_w']:.0f}x{qasper['avg_page_h']:.0f}")

    # Token/char ratio (calibrated from v3)
    # Using ~0.27 tokens/char as average across models (from v3 calibration)
    TOKEN_CHAR_RATIO = 0.27

    # Estimated output tokens
    O_QASPER = 50   # free-form/extractive QA
    O_SQUAD = 15    # extractive QA (short spans)

    models = ["qwen7b", "qwen32b", "qwen3vl", "pixtral", "internlm", "gemma", "gpt52"]

    results = {}

    print(f"\n{'='*80}")
    print("COMPUTING FLOPs")
    print("="*80)

    for dataset_name, stats, O_est in [("squad", squad, O_SQUAD), ("qasper", qasper, O_QASPER)]:
        results[dataset_name] = {}

        # Text tokens
        T = int(stats["avg_text_chars"] * TOKEN_CHAR_RATIO)

        print(f"\n{'─'*70}")
        print(f"Dataset: {dataset_name.upper()} (T={T} tokens, O={O_est})")
        print("─"*70)

        for model in models:
            cfg = MODEL_CONFIGS[model]
            L, d = cfg["L"], cfg["d"]

            # ── TEXT MODE ──
            text_flops = flops_prefill(T, L, d) + flops_decode(T, O_est, L, d)

            # ── IMAGE MODE ──
            if dataset_name == "squad":
                # Single image per sample: avg screenshot with question on top
                # Compute V for each of the 20 screenshots (questions vary per context)
                V_per_context = []
                for (w, h) in stats["img_sizes"]:
                    V_per_context.append(compute_visual_tokens(w, h, model))
                V_avg = np.mean(V_per_context)
                V_total = int(V_avg)

                # ViT FLOPs: single image
                vis_flops_list = []
                for (w, h) in stats["img_sizes"]:
                    v = compute_visual_tokens(w, h, model)
                    vis_flops_list.append(flops_vision_encoder(v, cfg))
                vis_flops = np.mean(vis_flops_list)

            else:
                # Qasper: multi-page PDF images
                # Compute V per page using avg page dimensions
                avg_w = int(qasper["avg_page_w"])
                avg_h = int(qasper["avg_page_h"])
                # First page is taller (question rendered on top, ~150px)
                V_first = compute_visual_tokens(avg_w, avg_h + 150, model)
                V_rest = compute_visual_tokens(avg_w, avg_h, model)

                avg_pages = qasper["avg_pages"]
                V_total = int(V_first + (avg_pages - 1) * V_rest)

                # ViT FLOPs: each page processed independently
                vis_flops_first = flops_vision_encoder(V_first, cfg)
                vis_flops_rest = flops_vision_encoder(V_rest, cfg)
                vis_flops = vis_flops_first + (avg_pages - 1) * vis_flops_rest

            # LLM image-mode FLOPs
            N_image = TEXT_OVERHEAD + V_total
            image_flops = vis_flops + flops_prefill(N_image, L, d) + flops_decode(N_image, O_est, L, d)

            ratio = image_flops / text_flops if text_flops > 0 else 0

            entry = {
                "avg_text_tokens": T,
                "avg_visual_tokens": V_total,
                "avg_output_tokens": O_est,
                "avg_pages": round(qasper["avg_pages"], 2) if dataset_name == "qasper" else 1,
                "avg_text_flops": int(text_flops),
                "avg_image_flops": int(image_flops),
                "flops_vision_encoder": int(vis_flops),
                "image_text_ratio": round(ratio, 2),
                "flops_text_tflops": round(text_flops / 1e12, 4),
                "flops_image_tflops": round(image_flops / 1e12, 4),
                "flops_vit_tflops": round(vis_flops / 1e12, 4),
            }
            results[dataset_name][model] = entry

            print(f"  {MODEL_NAMES[model]:<18} T={T:<6} V={V_total:<8} "
                  f"text={text_flops/1e12:>10.2f}T  image={image_flops/1e12:>10.2f}T  "
                  f"ratio={ratio:>7.1f}x")

    # Save results
    out_path = os.path.join(ANALYSIS_DIR, "flops_qasper_squad.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")

    # ── Summary Table ────────────────────────────────────────────────────

    print(f"\n{'='*130}")
    print("SUMMARY: FLOPs per Instance — Qasper & SQuAD")
    print("="*130)
    print(f"{'Dataset':<10} {'Model':<18} {'T':>6} {'V':>8} {'O':>4} {'Pg':>4} "
          f"{'Text (TF)':>12} {'Image (TF)':>12} {'ViT (TF)':>12} {'Img/Txt':>8}")
    print("-"*130)

    for dataset_name in ["squad", "qasper"]:
        for model in models:
            r = results[dataset_name][model]
            print(f"{dataset_name:<10} {MODEL_NAMES[model]:<18} {r['avg_text_tokens']:>6} "
                  f"{r['avg_visual_tokens']:>8} {r['avg_output_tokens']:>4} "
                  f"{r['avg_pages']:>4} "
                  f"{r['flops_text_tflops']:>12.2f} {r['flops_image_tflops']:>12.2f} "
                  f"{r['flops_vit_tflops']:>12.2f} {r['image_text_ratio']:>8.1f}x")
        if dataset_name == "squad":
            print()


if __name__ == "__main__":
    main()
