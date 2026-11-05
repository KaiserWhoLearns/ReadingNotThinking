#!/usr/bin/env python3
"""
Compute FLOPs for different image compression configs and compare against text-only baseline.

Uses the same formulas as output/compute_flops_accurate.py but sweeps across
canvas sizes and max_pixels settings to find the crossover point where
image-mode FLOPs drop below text-mode FLOPs.

Usage:
    python compute_compression_flops.py
    python compute_compression_flops.py --model qwen7b --text_tokens 81
"""

import json
import argparse
import math

# Model architecture configs (from compute_flops_accurate.py)
MODEL_CONFIGS = {
    "qwen7b":   {"L": 28, "d": 3584, "vit_L": 32, "vit_d": 1280},
    "qwen32b":  {"L": 80, "d": 8192, "vit_L": 32, "vit_d": 1280},
    "qwen3vl":  {"L": 28, "d": 3584, "vit_L": 32, "vit_d": 1280},
    "pixtral":  {"L": 40, "d": 5120, "vit_L": 24, "vit_d": 1024},
    "internlm": {"L": 32, "d": 4096, "vit_L": 24, "vit_d": 1024},
    "gemma":    {"L": 26, "d": 2048, "vit_L": 27, "vit_d": 1152},
    "gpt52":    {"L": 96, "d": 12288, "vit_L": 48, "vit_d": 1664},
}

# Average text tokens per dataset (from flops_analysis_v2.json)
AVG_TEXT_TOKENS = {
    "mmlu":      81.47,
    "arc":       80.86,
    "gsm8k":     74.84,
    "humaneval": 127.54,
    "mathvista": 69.21,
}

# Average output tokens per dataset+model (from flops_analysis_v2.json)
AVG_OUTPUT_TOKENS = {
    "mmlu":      9.34,   # qwen7b
    "arc":       10.53,
    "gsm8k":     4.67,
    "humaneval": 63.29,
    "mathvista": 2.92,
}

# Image mode prompt tokens (~16 tokens for the instruction)
IMAGE_PROMPT_TOKENS = 16

# Canvas sizes to evaluate
CANVAS_CONFIGS = [
    {"name": "1280x720",  "width": 1280, "height": 720},
    {"name": "896x504",   "width": 896,  "height": 504},
    {"name": "640x360",   "width": 640,  "height": 360},
    {"name": "448x448",   "width": 448,  "height": 448},
    {"name": "336x336",   "width": 336,  "height": 336},
    {"name": "280x280",   "width": 280,  "height": 280},
    {"name": "252x252",   "width": 252,  "height": 252},
    {"name": "224x224",   "width": 224,  "height": 224},
    {"name": "196x196",   "width": 196,  "height": 196},
    {"name": "168x168",   "width": 168,  "height": 168},
    {"name": "140x140",   "width": 140,  "height": 140},
]


def compute_visual_tokens(width, height, patch_size=14, merge_size=2):
    """Compute visual tokens: V = (W/14) * (H/14) / 4"""
    patches_w = width // patch_size
    patches_h = height // patch_size
    return (patches_w * patches_h) // (merge_size ** 2)


def smart_resize_tokens(width, height, max_pixels, factor=28, patch_size=14, merge_size=2):
    """Simulate Qwen's smart_resize and compute resulting visual tokens."""
    total_pixels = width * height
    if total_pixels > max_pixels:
        scale = math.sqrt(max_pixels / total_pixels)
        width = int(width * scale)
        height = int(height * scale)

    # Round to multiples of factor
    width = max(factor, (width // factor) * factor)
    height = max(factor, (height // factor) * factor)

    return compute_visual_tokens(width, height, patch_size, merge_size), width, height


def flops_prefill(N, L, d):
    """LLM prefill FLOPs: L * (24*N*d^2 + 4*N^2*d)"""
    return L * (24 * N * d**2 + 4 * N**2 * d)


def flops_decode(N_context, O, L, d):
    """LLM decode FLOPs with KV-cache."""
    total = 0
    for t in range(1, O + 1):
        context_len = N_context + t - 1
        total += L * (24 * d**2 + 4 * context_len * d)
    return total


def flops_vision(V, vit_L, vit_d):
    """Vision encoder FLOPs (ViT-like)."""
    return flops_prefill(V, vit_L, vit_d)


def compute_text_flops(T, O, L, d):
    """Total FLOPs for text-only mode."""
    return flops_prefill(T, L, d) + flops_decode(T, O, L, d)


def compute_image_flops(V, O, L, d, vit_L, vit_d, prompt_tokens=IMAGE_PROMPT_TOKENS):
    """Total FLOPs for image-only mode."""
    N_image = prompt_tokens + V
    f_vis = flops_vision(V, vit_L, vit_d)
    f_prefill = flops_prefill(N_image, L, d)
    f_decode = flops_decode(N_image, O, L, d)
    return f_vis + f_prefill + f_decode


def format_flops(flops):
    """Format FLOPs in human-readable form."""
    if flops >= 1e12:
        return f"{flops/1e12:.3f}T"
    elif flops >= 1e9:
        return f"{flops/1e9:.1f}G"
    else:
        return f"{flops/1e6:.0f}M"


def main():
    parser = argparse.ArgumentParser(description='Compute FLOPs for compression configs')
    parser.add_argument('--model', type=str, default='qwen7b',
                        choices=list(MODEL_CONFIGS.keys()),
                        help='Model to analyze')
    parser.add_argument('--dataset', type=str, default='mmlu',
                        choices=list(AVG_TEXT_TOKENS.keys()),
                        help='Dataset for text token baseline')
    parser.add_argument('--text_tokens', type=float, default=None,
                        help='Override avg text tokens (default: from dataset)')
    parser.add_argument('--output_tokens', type=float, default=None,
                        help='Override avg output tokens')
    parser.add_argument('--output', type=str, default=None,
                        help='Save results to JSON file')
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model]
    L, d = cfg["L"], cfg["d"]
    vit_L, vit_d = cfg["vit_L"], cfg["vit_d"]

    T = args.text_tokens or AVG_TEXT_TOKENS[args.dataset]
    O = int(args.output_tokens or AVG_OUTPUT_TOKENS[args.dataset])

    # Compute text-only baseline
    text_flops = compute_text_flops(T, O, L, d)

    print(f"{'='*90}")
    print(f"Compression FLOPs Analysis: {args.model} on {args.dataset}")
    print(f"{'='*90}")
    print(f"Model: L={L}, d={d}, ViT: L={vit_L}, d={vit_d}")
    print(f"Text tokens: T={T:.0f}, Output tokens: O={O}")
    print(f"Text-only FLOPs: {format_flops(text_flops)}")
    print()

    # Table header
    print(f"{'Canvas':<12} {'Pixels':>10} {'V tokens':>10} {'Vision FLOPs':>14} "
          f"{'LLM Prefill':>14} {'LLM Decode':>14} {'Total Image':>14} "
          f"{'vs Text':>8} {'Beat?':>6}")
    print('-' * 110)

    results = []
    for canvas in CANVAS_CONFIGS:
        w, h = canvas["width"], canvas["height"]
        V = compute_visual_tokens(w, h)
        pixels = w * h

        if V == 0:
            continue

        N_image = IMAGE_PROMPT_TOKENS + V
        f_vis = flops_vision(V, vit_L, vit_d)
        f_prefill = flops_prefill(N_image, L, d)
        f_decode = flops_decode(N_image, O, L, d)
        f_total = f_vis + f_prefill + f_decode

        ratio = f_total / text_flops
        beats = "YES" if ratio < 1.0 else "no"

        print(f"{canvas['name']:<12} {pixels:>10,} {V:>10} {format_flops(f_vis):>14} "
              f"{format_flops(f_prefill):>14} {format_flops(f_decode):>14} {format_flops(f_total):>14} "
              f"{ratio:>7.2f}x {beats:>6}")

        results.append({
            "canvas": canvas["name"],
            "width": w,
            "height": h,
            "pixels": pixels,
            "visual_tokens": V,
            "vision_flops": f_vis,
            "llm_prefill_flops": f_prefill,
            "llm_decode_flops": f_decode,
            "total_image_flops": f_total,
            "text_flops": text_flops,
            "ratio_vs_text": ratio,
            "beats_text": ratio < 1.0,
        })

    print()
    print(f"Text-only baseline: {format_flops(text_flops)} (T={T:.0f} tokens)")
    print()

    # Find crossover
    for i, r in enumerate(results):
        if r["beats_text"]:
            print(f"CROSSOVER: Image mode beats text at {r['canvas']} "
                  f"(V={r['visual_tokens']} tokens, ratio={r['ratio_vs_text']:.2f}x)")
            break
    else:
        print("No crossover found in tested canvas sizes.")

    # Also show max_pixels override approach
    print(f"\n{'='*90}")
    print("Alternative: Using max_pixels override on 1280x720 canvas")
    print(f"{'='*90}")
    print(f"{'max_pixels':>12} {'Eff. Size':>12} {'V tokens':>10} {'Total FLOPs':>14} {'vs Text':>8} {'Beat?':>6}")
    print('-' * 70)

    for max_px in [1003520, 501760, 200704, 100352, 78400, 50176, 25088]:
        V, ew, eh = smart_resize_tokens(1280, 720, max_px)
        if V == 0:
            continue
        f_total = compute_image_flops(V, O, L, d, vit_L, vit_d)
        ratio = f_total / text_flops
        beats = "YES" if ratio < 1.0 else "no"
        print(f"{max_px:>12,} {ew}x{eh:>5} {V:>10} {format_flops(f_total):>14} {ratio:>7.2f}x {beats:>6}")

    # Save results
    if args.output:
        output_data = {
            "model": args.model,
            "dataset": args.dataset,
            "text_tokens": T,
            "output_tokens": O,
            "text_flops": text_flops,
            "canvas_results": results,
        }
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
