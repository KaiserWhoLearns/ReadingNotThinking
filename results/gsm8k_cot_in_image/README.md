# GSM8K, Pure Image with chain-of-thought in the image

Predictions for GSM8K (test split, 1,319 questions) when *"Please think step-by-step."* is added to the end of the text rendered in the image. The model receives the image and no text prompt, except that InternVL3.5 keeps the thinking system prompt used for its other results in the paper.

| Model | Accuracy (%) | Correct | Median response (chars) |
|---|---|---|---|
| Qwen2.5-VL-7B | 40.41 | 533 | 20 |
| Qwen2.5-VL-32B | 95.07 | 1,254 | 1,024 |
| Qwen3-VL-8B | 86.96 | 1,147 | 424 |
| InternVL3-8B | 70.58 | 931 | 715 |
| InternVL3.5-8B | 95.53 | 1,260 | 1,415 |
| Pixtral-12B | 73.24 | 966 | 818 |

`summary.csv` has the same numbers plus truncation counts. No response is empty. 14 Qwen3-VL and 7 Pixtral responses hit the length limit.

## Files

`gsm8k_<model>_image_only.json` holds one record per question:

| Field | Meaning |
|---|---|
| `idx` | Question index in the GSM8K test split |
| `response` | Raw model output |
| `predicted` | Text inside `<answer>` tags, or null |
| `ground_truth` | Gold answer |
| `correct` | Result of `evaluate_numerical` in `benchmarks/run_benchmark_vllm.py`, which also accepts answers outside the tags |
| `finish_reason` | `stop`, or `length` if truncated |

## Settings

- **Rendering:** 1280x720, black DejaVuSans on white, using `create_question_image` from `data_utils/prepare_gsm8k_jsonl.py`. The renderer picks the largest font that fits, so the added sentence gives a smaller font on 653 images (by 4pt on 603, by 8pt on 50).
- **Sampling:** temperature 0.1, 10,000 max tokens, 4,096 max context. InternVL3.5 uses temperature 0.6, 16,384 max tokens and 32,768 max context.
- **Batching:** 128 concurrent requests. Sampling is not deterministic, so individual responses change with batch size. Against batch size 16 on the same questions, accuracy differed by 0.00 points for Qwen3-VL (n=512) and 1.25 for InternVL3 (n=1,120).
- **Environment:** vLLM 0.15.1, PyTorch 2.9.1 (CUDA 12.6), Transformers 4.57.6, mistral_common 1.12.0, on an NVIDIA H100.

Model revisions:

| Model | Revision |
|---|---|
| `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| `Qwen/Qwen2.5-VL-32B-Instruct` | `7cfb30d71a1f4f49a57592323337a4a4727301da` |
| `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| `OpenGVLab/InternVL3-8B` | `853e3a797a661694b1b8ece0cb72dc2b23e3dac9` |
| `OpenGVLab/InternVL3_5-8B-Instruct` | `27506812aa9914804018996329e895977ee2d0c8` |
| `mistralai/Pixtral-12B-2409` | `a5ca2b7a9421a35ea24411c46e970758b8d3c6a7` |

## Reproducing

```bash
python data_utils/prepare_gsm8k_jsonl.py --output_dir data/gsm8k_test --split test --font_path /path/to/DejaVuSans.ttf
python gsm8k_cot/render_cot_images.py --source_jsonl data/gsm8k_test/gsm8k_test.jsonl \
    --output_dir data/gsm8k_test_cot --font_path /path/to/DejaVuSans.ttf

python gsm8k_cot/run_image_only.py --model qwen3_8b --data_dir data/gsm8k_test_cot --output_dir output/gsm8k_cot
python gsm8k_cot/run_image_only.py --model internvl35 --data_dir data/gsm8k_test_cot --output_dir output/gsm8k_cot --max_model_len 32768
```

Model keys are `qwen7b`, `qwen32b`, `qwen3_8b`, `internlm`, `internvl35` and `pixtral`. A run resumes from `<model>_progress.jsonl` in the output directory.
