# Reading, Not Thinking

Code for [*Reading, Not Thinking: Understanding and Bridging the Modality Gap When Text Becomes Pixels in Multimodal LLMs*](https://arxiv.org/abs/2603.09095) (NeurIPS 2026).

```
data_utils/          dataset download and image rendering
core/                model wrappers, dataset loaders, OCR modes, prediction pipeline
benchmarks/          MMLU, ARC, GSM8K, HumanEval
gpt5/                GPT-5.2 runners
gpqa/                GPQA
qasper/              QASPER
squad/               SQuAD v2
compression/         image resolution and format sweeps
self_distillation/   self-distillation: teacher data, training, evaluation
```

## Setup

Python 3.10, on Linux with CUDA GPUs.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY for the GPT runners
set -a; source .env; set +a
```

Fonts are not included. Rendering uses `DejaVuSans.ttf`; the typeface variants expect
`fonts/DejaVuSansMono.ttf` and `fonts/Priestacy.otf`.

Run all commands from the repository root.

## Preparing data

```bash
python data_utils/prepare_gsm8k_jsonl.py --output_dir data/gsm8k_test --split test --font_path /path/to/DejaVuSans.ttf
```

`prepare_arc_jsonl.py`, `prepare_humaneval_jsonl.py`, `prepare_mmlu_jsonl.py` and `prepare_gpqa_jsonl.py`
work the same way. Rendered images include the answer instruction; add `--no_instruction` to leave it
out. `--ablation typeface` and `--ablation color` render the font and color variants.

## Input modes

| Flag | What the model receives |
|---|---|
| `text` | The question as text |
| `image` | The rendered image only. Include the answer instruction when rendering the image. |
| `mixed` | The rendered image, plus the instruction as text |
| `ocr_v3` | OCR-1P: the model transcribes the image and answers in one pass |
| `ocr_v2` | OCR-2P: the model transcribes the image, then answers from the transcription |

## Running inference

**MMLU, ARC, GSM8K and HumanEval with vLLM.** Model keys are `qwen7b`, `qwen32b`, `qwen3_8b`,
`internlm`, `internvl35` and `pixtral`. Add `--resume` to continue an interrupted run.

```bash
python benchmarks/run_benchmark_vllm.py --model qwen3_8b --benchmark gsm8k --mode image --data_dir data/gsm8k_test
python benchmarks/run_humaneval_vllm.py --model qwen3_8b --mode image --data_dir data/humaneval_test
python benchmarks/run_ocr_vllm.py --model qwen3_8b --benchmark gsm8k --mode ocr_v3 --data_dir data/gsm8k_test
```

The vLLM benchmark and OCR runners default to batch size 8 and temperature 0.1
(0.2 for HumanEval answers). The generation limit is 1,024 tokens, or 4,096
for OCR-1P. The `--mode image` runners require an image for every sample.
For HumanEval scoring, use a container or VM to run model-written code.

**Pipeline evaluators.**

```bash
python benchmarks/evaluate_arc.py --model qwen7b --dataset data/arc_test/arc_test.jsonl --data_type image
python benchmarks/evaluate_gsm8k.py --model qwen7b --dataset data/ablation_data/typeface/Priestacy/gsm8k_test_images \
    --data_type image --split test --batch_size 8 --max_tokens 1024 --save_predictions --extract_answer --relaxed_accuracy \
    --output_dir output/typeface/Priestacy/gsm8k
```

**GPT-5.2.** Use `run_mmlu_gpt52_concurrent.py` for MMLU and
`run_benchmark_gpt52_concurrent.py --benchmark arc` for ARC.
The GPT-5.2 runners use the same temperatures and token budgets with up to 8
concurrent requests. They use reasoning effort `none` to enable explicit temperature.

```bash
python gpt5/run_benchmark_gpt52_concurrent.py --benchmark gsm8k --mode image \
    --data_file data/gsm8k_test/gsm8k_test.jsonl --image_dir data/gsm8k_test/gsm8k_test_images
python gpt5/run_ocr_gpt52_async.py --benchmark gsm8k --mode ocr_v3 \
    --data_file data/gsm8k_test/gsm8k_test.jsonl --image_dir data/gsm8k_test/gsm8k_test_images
```

**GPQA.** Runs `text`, `image`, `mixed`, `ocr_1pass` and `ocr_2pass` unless `--conditions` is given.
`validate_gpqa_gpt5.py` is the GPT-5.2 version.

```bash
python gpqa/validate_gpqa_5conditions.py --model Qwen/Qwen3-VL-8B-Instruct --font_path fonts/NotoSansMath.otf --output output/gpqa_qwen3vl.json
```

**QASPER.** Download the questions and PDFs first. There is one script per model and input mode:

| Input | Script |
|---|---|
| Text | `<model>_pure_text.py`, `internvl*_infe.pure_text.py` |
| Image, question in the image | `<model>_infe.pure_img.py`, `qasper_pure_img_vllm.py` |
| Image, question as text | `<model>_infe.py`, `qasper_instr_img_vllm.py` |
| Transcribe and answer in one pass | `<model>_infe.ocr2.py` |
| Transcribe, then answer from the transcription | `<model>_infe.ocr1.py`, `qasper_ocr1_vllm.py` |

```bash
(cd qasper/dataset && python download_qasper.py && python download_pdf.py)
python qasper/qasper_pure_img_vllm.py --qasper_json QASPER_JSON --pdfs_dir PDF_DIR --output_dir output/qasper \
    --model_path Qwen/Qwen3-VL-8B-Instruct
```

`qasper/render_qasper_pdfs.py` renders the paper text into PDFs.

**SQuAD v2.** `--mode` is `instr_img`, `pure_img`, `ocr1p` or `ocr2p`; `squad_modes_gpt.py` takes the
same arguments for GPT-5. The question subset and its Wikipedia screenshots are not included.

```bash
python squad/squad_modes_vllm.py --squad_json SUBSET_JSON --images_dir SCREENSHOTS --mode pure_img --font_path /path/to/font.ttf \
    --model_path Qwen/Qwen3-VL-8B-Instruct --tag qwen3vl_pure_img --output_dir output/squad
```

**Resolution and format.** `create_compressed_images.py` renders the MMLU variants. The GSM8K and
HumanEval sweeps read the image folders listed in `CONFIGS` at the top of each script, and send
requests to a local vLLM server:

```bash
python compression/create_compressed_images.py --source_dir data/mmlu_image_no_instruction --font_path /path/to/font.ttf \
    --output_base data/mmlu_compressed --all_configs
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-VL-8B-Instruct --max-model-len 16384 \
    --limit-mm-per-prompt image=1 --port 8000
python compression/run_compression_gsm8k.py --output_dir output/compression
python compression/run_compression_humaneval.py --output_dir output/compression --run_text
```

## Self-distillation

Generate text-mode responses from the model, train on them with images as input, then evaluate.

```bash
python self_distillation/generate_gsm8k_distill_data.py --model Qwen/Qwen3-VL-8B-Instruct --output TRACES
python self_distillation/train_distill_qwen3vl_bf16.py --dataset gsm8k --model_id Qwen/Qwen3-VL-8B-Instruct \
    --student_modality image --pure_image --distill_data TRACES --correct_only --lm_only \
    --lora_r 64 --lora_alpha 128 --batch_size 4 --grad_accum 4 --epochs 2 --lr 2e-4 --max_seq_len 8192 \
    --font_path /path/to/font.ttf --output_dir adapters/qwen3vl_gsm8k
python self_distillation/evaluate_gsm8k_lora_vllm.py --lora_path adapters/qwen3vl_gsm8k --base_model Qwen/Qwen3-VL-8B-Instruct \
    --pure_image --output_prefix output/qwen3vl_gsm8k
```

- `generate_mmlu_distill_data.py` produces MMLU training data.
- `train_distill_internvl.py` and `evaluate_gsm8k_lora_internvl_vllm.py` are the InternVL3-8B versions.
- `validate_{arc,mmlu,humaneval}_*.py` and `gpqa/validate_gpqa_5conditions.py --lora_path` evaluate an
  adapter on the other benchmarks, and `evaluate_mmmu_pro.py` on MMMU-Pro.
- `eval_base_gsm8k.py` evaluates the base model with the same prompts.
- `self_distill.py` trains with Unsloth QLoRA; `--lm_only` and `--vit_only` choose which parts get
  adapters, and `--correct_only` keeps only correct teacher responses.

## Citation

```bibtex
@inproceedings{sun2026reading,
  title     = {Reading, Not Thinking: Understanding and Bridging the Modality Gap When Text Becomes Pixels in Multimodal LLMs},
  author    = {Sun, Kaiser and Yuan, Xiaochuang and Liu, Hongjun and Zhao, Chen and Zhang, Cheng and Dredze, Mark and Bai, Fan},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2603.09095}
}
```
