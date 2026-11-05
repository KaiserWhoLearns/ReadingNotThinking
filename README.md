<div align="center">

# Reading, Not Thinking

### Understanding and Bridging the Modality Gap When Text Becomes Pixels in Multimodal LLMs

[![arXiv](https://img.shields.io/badge/arXiv-2603.09095-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2603.09095)
[![Python 3.10](https://img.shields.io/badge/python-3.10-3776ab?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![Cite](https://img.shields.io/badge/cite-BibTeX-555555)](#citation)

**Kaiser Sun**<sup>1\*</sup>, **Xiaochuang Yuan**<sup>2\*</sup>, **Hongjun Liu**<sup>3\*</sup>, **Chen Zhao**<sup>3</sup>,
**Cheng Zhang**<sup>4</sup>, **Mark Dredze**<sup>1</sup>, **Fan Bai**<sup>1</sup>

<sup>1</sup>Johns Hopkins University · <sup>2</sup>Amazon · <sup>3</sup>New York University · <sup>4</sup>Texas A&M University

<sub>\*Equal contribution.</sub>

<img src="assets/teaser.png" alt="The five input modes compared in the paper: Pure Text, Pure Image, Instr.+Image, OCR-2P and OCR-1P" width="100%">

<sub>The five input modes compared in the paper.</sub>

</div>

Multimodal LLMs can read text presented as images, yet they often perform worse than when
they receive the same content as text. We evaluate seven models across seven benchmarks in
five input modes to diagnose this modality gap.

- **The gap is sensitive to rendering.** Font and resolution matter, and natural document
  images often show much smaller gaps.
- **Image input suppresses reasoning.** A grounded-theory analysis of over 5,000 errors finds
  that most models produce 8.6–85× shorter outputs that skip step-by-step reasoning.
- **Reluctance to reason drives the gap,** not a failure of perception or knowledge retrieval.
- **Self-distillation closes it.** Fine-tuning a model on its own text-mode reasoning traces,
  paired with image inputs, raises image-mode accuracy to match or exceed text mode, and the
  gains transfer to unseen benchmarks without catastrophic forgetting.

## About this repository

Code for running the experiments and rebuilding the figures and tables of the paper.

The study presents the same benchmark content as text and as pixels, runs every model in each
input mode, and scores the outputs on the same items. It covers seven benchmarks:

| Benchmark | Items | Task | Code |
|---|---|---|---|
| MMLU | 14,042 | Multiple-choice knowledge | `benchmarks/` |
| ARC | 1,172 | Multiple-choice science | `benchmarks/` |
| GPQA (main) | 448 | Multiple-choice graduate science | `gpqa/` |
| GSM8K | 1,319 | Math word problems | `benchmarks/` |
| HumanEval | 164 | Code generation | `benchmarks/` |
| QASPER | 1,445 | Questions over arXiv PDFs | `qasper/` |
| SQuAD v2 | 100 | Questions over Wikipedia pages | `squad/` |

Models: GPT-5.2 (OpenAI), Qwen2.5-VL-7B and -32B and Qwen3-VL-8B (Alibaba), InternVL3-8B and
InternVL3.5-8B (OpenGVLab), and Pixtral-12B (Mistral). The vLLM runners define them in
`MODEL_CONFIGS` at the top of each `benchmarks/run_*_vllm.py`. MMMU-Pro appears only as a
control for self-distillation.

## Repository layout

```
core/                model wrappers, dataset loaders, OCR modes, prediction pipeline
data_utils/          dataset download and image rendering
benchmarks/          MMLU, ARC, GSM8K, HumanEval: vLLM runners (run_*_vllm.py), pipeline
                     evaluators (evaluate_*.py) and scoring (eval_modes.py)
gpt5/                GPT-5.2 runners and result conversion
gpqa/                GPQA, all input modes
qasper/              QASPER: download, rendering, inference and judging
squad/               SQuAD: inference in each input mode and judging
compression/         resolution and compression sweeps
handwriting_ocr/     transcription check on the handwriting images
self_distillation/   teacher traces, training, evaluation, MMMU-Pro control
error_analysis/      grounded-theory error taxonomy and inter-annotator comparison
figures/             every paper figure and table: statistics (gen_*.py, sig_*.py), plots
                     (plot_*.py), table builders, and the paper's table layouts (tables/)
make_paper_artifacts.sh   rebuild the figures and tables from raw predictions on disk
```

## Setup

Python 3.10, on Linux with CUDA GPUs for the vLLM runs.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in the API key if you run the paid steps
set -a; source .env; set +a
```

Additional requirements:

- **Fonts**, which are not included. Rendering needs `DejaVuSans.ttf`, the font used for the
  paper's images. The typeface ablation expects `fonts/DejaVuSansMono.ttf` and
  `fonts/Priestacy.otf`, and GPQA expects `fonts/NotoSansMath.otf`.
- **`OPENAI_API_KEY`**, for the GPT-5.2 and GPT-5 runners, the QASPER and SQuAD judges and the
  error analysis. The GPT-5.2 runners also accept a local, git-ignored `.openai_key` file.

All commands below are run from the repository root. Raw predictions are read from `data/` and
derived products are written to `output/`. Set `VSLM_DATA_DIR` or `VSLM_OUTPUT_DIR` to use other
locations.

## Preparing data

```bash
python data_utils/prepare_gsm8k_jsonl.py --output_dir data/gsm8k_test --split test --font_path /path/to/DejaVuSans.ttf
```

`prepare_arc_jsonl.py`, `prepare_humaneval_jsonl.py`, `prepare_mmlu_jsonl.py` and
`prepare_gpqa_jsonl.py` follow the same pattern. Except for GPQA, `--no_instruction` leaves the
answer instruction out of the image, for Instr.+Image.

## Running the experiments

At the paper's settings, inference across all models, benchmarks and modes took about 1,000
GPU-hours on 80GB A100 and H100 GPUs. The GPT-5.2 runners, the judges and the error analysis call
paid APIs; the error analysis cost about $500, including preliminary runs.

**vLLM runners.** One model and mode per run; runs can continue with `--resume`. Model keys are
`qwen7b`, `qwen32b`, `qwen3_8b`, `internlm`, `internvl35` and `pixtral`.

```bash
python benchmarks/run_benchmark_vllm.py --model qwen3_8b --benchmark gsm8k --mode text --data_dir data/gsm8k_test
python benchmarks/run_benchmark_vllm.py --model qwen3_8b --benchmark gsm8k --mode image --data_dir data/gsm8k_test
python benchmarks/run_humaneval_vllm.py --model qwen3_8b --mode image --data_dir data/humaneval_test
python benchmarks/run_ocr_vllm.py --model qwen3_8b --benchmark gsm8k --mode ocr_v3 --data_dir data/gsm8k_test    # OCR-1P
python benchmarks/run_ocr_vllm.py --model qwen3_8b --benchmark gsm8k --mode ocr_v2 --data_dir data/gsm8k_test    # OCR-2P
```

HumanEval scoring executes model-written code, so run it in a container or VM.

**Pipeline evaluators.**

```bash
python benchmarks/evaluate_arc.py --model qwen7b --dataset data/arc_test/arc_test.jsonl --data_type image
```

**GPT-5.2.**

```bash
python gpt5/run_benchmark_gpt52_concurrent.py --benchmark gsm8k --mode image \
    --data_file data/gsm8k_test/gsm8k_test.jsonl --image_dir data/gsm8k_test/gsm8k_test_images
python gpt5/run_ocr_gpt52_async.py --benchmark gsm8k --mode ocr_v3 \
    --data_file data/gsm8k_test/gsm8k_test.jsonl --image_dir data/gsm8k_test/gsm8k_test_images
```

**GPQA.**

```bash
python gpqa/validate_gpqa_5conditions.py --model Qwen/Qwen3-VL-8B-Instruct --font_path fonts/NotoSansMath.otf --output output/gpqa_qwen3vl.json
```

**QASPER.** Inference needs the PDFs.

```bash
(cd qasper/dataset && python download_qasper.py && python download_pdf.py)
python qasper/qasper_pure_img_vllm.py --qasper_json QASPER_JSON --pdfs_dir PDF_DIR --output_dir output/qasper --model_path Qwen/Qwen3-VL-8B-Instruct
python qasper/calculate_acc.py --input_file PREDICTIONS --output_file JUDGED
```

**SQuAD.** The paper's SQuAD cells came from an earlier script that is not in this repository,
so the prompts in `squad/` may differ from the ones behind the published numbers. The
100-question subset and its Wikipedia screenshots are not included either. `--mode` is `instr_img`,
`pure_img`, `ocr1p` or `ocr2p`.

```bash
python squad/squad_modes_vllm.py --squad_json SUBSET_JSON --images_dir SCREENSHOTS --mode pure_img --font_path /path/to/font.ttf \
    --model_path Qwen/Qwen3-VL-8B-Instruct --tag qwen3vl_pure_img --output_dir output/squad
python squad/judge_squad.py --dir output/squad
```

**Rendering ablations.** `--ablation typeface` or `--ablation color` renders the alternative
images, and the pipeline evaluators run on them.

```bash
python data_utils/prepare_gsm8k_jsonl.py --split test --font_path fonts/DejaVuSansMono.ttf --ablation typeface
python benchmarks/evaluate_gsm8k.py --model qwen7b --dataset data/ablation_data/typeface/Priestacy/gsm8k_test_images \
    --data_type image --split test --batch_size 8 --max_tokens 1024 --save_predictions --extract_answer --relaxed_accuracy \
    --output_dir output/ablation/typeface/Priestacy/gsm8k
```

**Handwriting transcription.** The transcription pass of OCR-2P on the Priestacy images, joined
with the handwriting image-mode run (`RUN`) from the step above.

```bash
P=data/ablation_data/typeface/Priestacy
python handwriting_ocr/handwriting_ocr_wer.py --model Qwen/Qwen3-VL-8B-Instruct --images $P/gsm8k_test_images --gold $P/gsm8k_test.jsonl \
    --imagemode RUN --dataset gsm8k --out output/handwriting_ocr/hw_qwen3vl_gsm8k
python handwriting_ocr/rescore_hw_ocr.py --dataset gsm8k --label Qwen3-VL-8B --pred output/handwriting_ocr/hw_qwen3vl_gsm8k.jsonl \
    --gold $P/gsm8k_test.jsonl --imagemode RUN --out output/handwriting_ocr/rescored/qwen3vl_gsm8k
python handwriting_ocr/hw_ocr_table.py
```

**Resolution and compression.** `compression/run_compression_gsm8k.py` and
`run_compression_humaneval.py` talk to a local vLLM server; the start command is in each
script's docstring.

```bash
python compression/create_compressed_images.py --help
```

**Self-distillation.** Collect text-mode traces, train with images as input, then evaluate. A run
took about 2 hours per model on GSM8K and 3 on MMLU, on one 80GB H100.

```bash
python self_distillation/generate_gsm8k_distill_data.py --model Qwen/Qwen3-VL-8B-Instruct --output TRACES
python self_distillation/train_distill_qwen3vl_bf16.py --dataset gsm8k --model_id Qwen/Qwen3-VL-8B-Instruct \
    --student_modality image --pure_image --distill_data TRACES --correct_only --lm_only \
    --lora_r 64 --lora_alpha 128 --batch_size 4 --grad_accum 4 --epochs 2 --lr 2e-4 --max_seq_len 8192 \
    --font_path /path/to/font.ttf --output_dir adapters/qwen3vl_gsm8k
python self_distillation/evaluate_gsm8k_lora_vllm.py --lora_path adapters/qwen3vl_gsm8k --base_model Qwen/Qwen3-VL-8B-Instruct \
    --pure_image --output_prefix output/qwen3vl_gsm8k
```

`train_distill_internvl.py` is the InternVL3 equivalent, `validate_{arc,mmlu,humaneval}_*.py`
evaluate on other benchmarks, and `self_distill.py` covers the ablation. The MMMU-Pro control is
`evaluate_mmmu_pro.py`. Trained adapters are not included.

**Error analysis.**

```bash
python error_analysis/run_pipeline.py phase1 FILES...
python error_analysis/run_pipeline.py phase2 PHASE1_CODES NEW_FILE
python error_analysis/phase3_classify_errors.py --help
```

## Rebuilding the figures and tables

Once the raw predictions are on disk:

```bash
./make_paper_artifacts.sh      # or: PYTHON=/path/to/python ./make_paper_artifacts.sh
```

This makes no API calls and needs no GPU, although it executes model-written HumanEval code to
score it. It writes figures to `output/figures/`, LaTeX tables to `output/tables/` and statistics
to `output/analysis/`.

Raw predictions are not in this repository. The scripts read these folders under `data/`, and stop
if a required cell is missing:

| Folder | Contents |
|---|---|
| `VSLM_output/v2_{mmlu,arc,gpqa,gsm8k,humaneval}_complete/` | Main results, per model and mode |
| `VSLM_output/v2_ocr_1p/`, `v2_ocr_2p/`, `v2_internvl35_ocr2p/` | OCR-1P and OCR-2P |
| `VSLM_output/eval_and_compress/{ablation,compression}/` | Rendering ablations and resolution sweep |
| `VSLM_output/complete_results/SQuAD/` | SQuAD, per question |
| `vslm_paper_data_package/` | Self-distillation (`03_`), error classifications (`05_`) and earlier main results (`01_`) |
| `flops_accurate.json` | FLOPs ratios |

Each table cell is read from the file whose recomputed accuracy matches the printed number, using
`figures/paper_values.py`. A cell with no matching file is marked as unverified, not filled in from
a nearby run.

| Paper artifact | Script |
|---|---|
| Overall performance, HumanEval (significance markers) | `figures/sig_table1_gaps.py`, `figures/annotate_significance.py` |
| QASPER and SQuAD; full results on all datasets | `figures/build_full_results.py` |
| Self-distillation results (significance markers) | `figures/sig_table3_selfdistill.py`, `figures/annotate_significance.py` |
| Self-distillation ablation | `self_distillation/self_distill.py` |
| Rendering ablations figure and its statistics | `figures/sig_rendering.py`, `figures/plot_typeface_ablation.py` |
| Resolution curves | `figures/plot_resolution_curves.py` |
| Error taxonomy | `figures/plot_error_taxonomy.py` |
| Error distributions and their statistics | `figures/sig_error_analysis.py`, `figures/plot_error_distributions.py` |
| Output lengths; appendix statistics tables | `figures/gen_table1_lengths.py`, `figures/gen_table3_lengths.py`, `figures/build_appendix_tables.py` |
| Corrected OCR scores used throughout | `figures/rescore_ocr1p.py`, `figures/prepare_corrected_scores.py` |
| Task accuracy vs. WER and CER | `figures/plot_ocr_correlation.py` |
| FLOPs ratios | `figures/compute_flops_accurate.py`, `figures/compute_flops_qasper_squad.py`, `figures/make_flops_table.py` |
| Handwriting transcription | `handwriting_ocr/hw_ocr_table.py` |
| Inter-annotator agreement | `error_analysis/inter_annotator/compare_annotators.py` |

Several tables were laid out by hand. `figures/tables/` holds those layouts, and the scripts copy
them to `output/tables/` before filling in rows and significance markers. `figures/gen_colored_tables.py`
holds the cell shading and writes its own copies to `output/tables/shaded/`. The dataset statistics,
FLOPs, handwriting and self-distillation ablation tables are used as laid out.

## Citation

If you use this code or our findings, please cite the paper. The entry is also in
[`CITATION.bib`](CITATION.bib).

```bibtex
@inproceedings{sun2026reading,
  title     = {Reading, Not Thinking: Understanding and Bridging the Modality Gap When Text Becomes Pixels in Multimodal LLMs},
  author    = {Sun, Kaiser and Yuan, Xiaochuang and Liu, Hongjun and Zhao, Chen and Zhang, Cheng and Dredze, Mark and Bai, Fan},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2603.09095}
}
```

## License

MIT; see [LICENSE](LICENSE).

## How Pure Image inputs are built

The scripts do not all send the same input in image mode:

| Script | What the model receives |
|---|---|
| `benchmarks/run_benchmark_vllm.py --mode image`, `benchmarks/run_humaneval_vllm.py --mode image` | Image, plus the answer instruction as a text prompt |
| `gpt5/run_*_concurrent.py --mode image` | Image, plus the answer instruction as a text prompt |
| `gpqa/validate_gpqa_*.py`, `image` condition | Image, plus a short instruction as a text prompt |
| `benchmarks/evaluate_{arc,gsm8k,mmlu}.py --data_type image` | Image only |

In the vLLM runners, InternVL3.5 also uses a thinking system prompt with temperature 0.6 and up to
16,384 tokens. If an image file is missing, `run_benchmark_vllm.py` and `run_humaneval_vllm.py` send
the instruction text alone without raising an error, so check that your image paths resolve.

The paper's experiments ran over several months in more than one environment. `requirements.txt`
pins a recent working set of versions, and results may differ slightly under them.
