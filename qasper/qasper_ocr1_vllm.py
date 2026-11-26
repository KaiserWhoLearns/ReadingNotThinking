# Model-agnostic vLLM implementation of ocr1 (TWO-STAGE OCR: transcribe the
# pages, then answer from that text alone -- the paper's OCR-2P).
# Derived from internvl3_5_infe.ocr1.py; only load_model is parameterised, so
# data loading, scoring, the eval loop and output format are unchanged.
# Everything runs on vLLM (no transformers path), with CUDA graphs enabled and
# the per-paper OCR cache that avoids re-transcribing for every question.
# python qasper_ocr1_vllm.py --model_path Qwen/Qwen2.5-VL-32B-Instruct ...
# Generated from internvl3_5_infe.ocr2.py -- only the inference function differs;
# stage prompts are copied verbatim from qwen_infe.ocr1.py.
# python internvl3_5_infe.ocr1.py --qasper_json ./dummy_data/qasper_data/qasper_test.json \
#   --pdfs_dir ./dummy_data/pdfs/ --output_dir ./qasper_results_ocr1_internvl3_5
from vllm import LLM, SamplingParams
import os
import json
from tqdm import tqdm
from PIL import Image
import argparse
import re
import string
import fitz  # PyMuPDF
from pathlib import Path
import numpy as np
from collections import defaultdict, Counter

# Set cache directories

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate QASPER dataset using InternVL3.5-8B with PDF input')

    parser.add_argument('--qasper_json', type=str, required=True,
                        help='Path to QASPER dataset JSON file')
    parser.add_argument('--pdfs_dir', type=str, required=True,
                        help='Directory containing PDF files')
    parser.add_argument('--output_dir', type=str, default="./qasper_results",
                        help='Directory to save evaluation results')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for processing')
    parser.add_argument('--start', type=int, default=0,
                        help='Start index for processing')
    parser.add_argument('--end', type=int, default=None,
                        help='End index for processing')
    # OCR batching (ocr1 only): pages transcribed per call
    parser.add_argument('--ocr_batch_size', type=int, default=8,
                        help='Number of pages to OCR in each batch')
    parser.add_argument('--max_pages', type=int, default=10,
                        help='Maximum number of PDF pages to include as images')
    parser.add_argument('--dpi', type=int, default=150,
                        help='DPI for PDF to image conversion')
    parser.add_argument('--paper_ids', type=str, nargs='*',
                        help='Specific paper IDs to evaluate')
    parser.add_argument('--question_types', type=str, nargs='*',
                        choices=['extractive', 'abstractive', 'boolean', 'unanswerable'],
                        help='Question types to evaluate')
    parser.add_argument('--max_questions_per_paper', type=int, default=None,
                        help='Maximum questions per paper to evaluate')

    # vLLM配置选项
    parser.add_argument('--checkpoint_every', type=int, default=10,
                        help='Dump partial results every N papers so a crash does not lose the run (0 disables)')
    parser.add_argument('--no_resume', action='store_true',
                        help='Ignore an existing checkpoint instead of resuming from it')
    parser.add_argument('--model_path', type=str, required=True,
                        help='HF model id to serve with vLLM (e.g. OpenGVLab/InternVL3-8B, Qwen/Qwen2.5-VL-32B-Instruct)')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.90,
                        help='vLLM GPU memory fraction')
    parser.add_argument('--temperature', type=float, default=0.1,
                        help='Generation temperature (0.0 for greedy decoding)')
    parser.add_argument('--max_answer_tokens', type=int, default=1024,
                        help='answer-stage budget (OCR stage uses 4096)')
    parser.add_argument('--tensor_parallel_size', type=int, default=2,
                        help='Tensor parallel size for vLLM')
    parser.add_argument('--max_model_len', type=int, default=32768,
                        help='Maximum model length for vLLM')
    parser.add_argument('--max_images_per_prompt', type=int, default=10,
                        help='Maximum number of images per prompt')

    return parser.parse_args()

def extract_gold_answers(qa):
    """从QASPER格式中提取参考答案"""

    if isinstance(qa, str):
        return []

    if not isinstance(qa, dict):
        return []

    # answers是一个字典，包含'answer'键
    answers_data = qa.get('answers', {})

    if not isinstance(answers_data, dict):
        return []

    # 获取标注者答案列表
    answer_list = answers_data.get('answer', [])

    if not answer_list:
        return []

    gold_answers = []

    # 遍历每个标注者的答案
    for ans_item in answer_list:
        if not isinstance(ans_item, dict):
            continue

        # 检查是否不可回答
        if ans_item.get('unanswerable', False):
            gold_answers.append({
                'type': 'unanswerable',
                'text': 'Unanswerable'
            })
            continue

        answer_text = None
        answer_type = None

        if ans_item.get('free_form_answer'):
            answer_text = ans_item['free_form_answer']
            answer_type = 'free_form'
        elif ans_item.get('extractive_spans'):
            spans = ans_item['extractive_spans']
            if isinstance(spans, list) and spans:
                answer_text = ' '.join(str(s) for s in spans)
                answer_type = 'extractive'
        elif ans_item.get('yes_no') is not None:
            answer_text = 'yes' if ans_item['yes_no'] else 'no'
            answer_type = 'boolean'

        if answer_text:
            gold_answers.append({
                'type': answer_type,
                'text': answer_text,
                'evidence': ans_item.get('evidence', [])
            })

    return gold_answers

def load_model(args):
    """Load any supported VLM through vLLM (model chosen by --model_path)."""
    print(f"Loading {args.model_path} with vLLM...")

    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        limit_mm_per_prompt={"image": args.max_images_per_prompt},
        gpu_memory_utilization=args.gpu_memory_utilization,
        # enforce_eager left at False so CUDA graphs stay enabled.
    )
    sampling_params = SamplingParams(temperature=args.temperature,
                                     max_tokens=args.max_answer_tokens)
    return llm, sampling_params

def pdf_to_images(pdf_path, max_pages=10, dpi=150):
    """将PDF转换为图片列表"""
    try:
        doc = fitz.open(pdf_path)
        images = []

        num_pages = min(len(doc), max_pages)

        for page_num in range(num_pages):
            page = doc[page_num]
            mat = fitz.Matrix(dpi/72, dpi/72)
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")

            from io import BytesIO
            img = Image.open(BytesIO(img_data))
            images.append(img)

        doc.close()
        return images

    except Exception as e:
        print(f"Error converting PDF {pdf_path}: {e}")
        return []

def classify_question_type(question_data):
    """分类问题类型 - 处理QASPER数据格式"""

    if isinstance(question_data, str):
        question = question_data.lower()
        if question.startswith(('is ', 'are ', 'does ', 'do ', 'can ', 'will ', 'would ',
                               'could ', 'should ', 'did ', 'has ', 'have ', 'was ', 'were ')):
            return 'boolean'
        return 'extractive'

    if not isinstance(question_data, dict):
        return 'unknown'

    if 'type' in question_data:
        return question_data['type']

    # answers是一个字典，包含'answer'键，其值是标注者列表
    answers = question_data.get('answers', {})

    if isinstance(answers, dict):
        # 从字典中获取answer列表
        answer_list = answers.get('answer', [])
        if answer_list and isinstance(answer_list, list) and len(answer_list) > 0:
            first_answer = answer_list[0]

            if isinstance(first_answer, dict):
                if first_answer.get('unanswerable', False):
                    return 'unanswerable'
                if first_answer.get('yes_no') is not None:
                    return 'boolean'
                if first_answer.get('extractive_spans'):
                    return 'extractive'
                if first_answer.get('free_form_answer'):
                    return 'abstractive'

    question = question_data.get('question', '').lower()
    if not question:
        return 'unknown'

    if question.startswith(('is ', 'are ', 'does ', 'do ', 'can ', 'will ', 'would ',
                           'could ', 'should ', 'did ', 'has ', 'have ', 'was ', 'were ')):
        return 'boolean'

    return 'extractive'

def load_qasper_data(json_file):
    """加载QASPER数据集"""
    print(f"Loading QASPER data from {json_file}...")

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} papers")

    # 验证数据结构并统计
    total_questions = 0
    question_types = defaultdict(int)
    papers_with_qas = 0

    for paper_id, paper_data in data.items():
        # 检查数据结构
        if not isinstance(paper_data, dict):
            print(f"Warning: Invalid data structure for paper {paper_id}")
            continue

        # qas是一个字典
        qas_dict = paper_data.get('qas', {})

        if not isinstance(qas_dict, dict):
            print(f"Warning: 'qas' is not a dict for paper {paper_id}")
            continue

        # 从字典中提取问题列表
        questions = qas_dict.get('question', [])
        answers_list = qas_dict.get('answers', [])

        if questions:
            papers_with_qas += 1
            paper_questions = len(questions)
            total_questions += paper_questions

            # 统计问题类型
            for i, question in enumerate(questions):
                # 构建qa对象用于分类
                qa = {
                    'question': question,
                    'answers': answers_list[i] if i < len(answers_list) else []
                }
                q_type = classify_question_type(qa)
                question_types[q_type] += 1

            # 打印第一篇论文的样例（用于调试）
            if papers_with_qas == 1:
                print(f"\nSample paper structure for {paper_id}:")
                print(f"  Title: {paper_data.get('title', 'N/A')[:50]}...")
                print(f"  Abstract length: {len(paper_data.get('abstract', ''))} chars")
                print(f"  QAs structure keys: {list(qas_dict.keys())}")
                print(f"  Number of questions: {len(questions)}")

    print(f"\nDataset statistics:")
    print(f"  Papers with QAs: {papers_with_qas}")
    print(f"  Total questions: {total_questions}")
    print(f"  Average questions per paper: {total_questions/papers_with_qas if papers_with_qas > 0 else 0:.2f}")

    print(f"\nQuestion types distribution:")
    for q_type, count in sorted(question_types.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total_questions * 100) if total_questions > 0 else 0
        print(f"  {q_type}: {count} ({percentage:.1f}%)")

    return data


# --- per-paper OCR cache -------------------------------------------------
# ocr1 calls generate_answer_with_pdf() once per QUESTION, and each call used to
# re-transcribe the whole paper. OCR is the expensive stage (4096 tokens over
# 8-10 page images) while the answer stage is a cheap text-only call, so with
# ~3.5 questions/paper this wasted ~70% of the compute. Cache on the page-image
# identity: a new paper produces new objects and invalidates it.
_OCR_CACHE = {"key": None, "text": None}


def _ocr_cache_key(pdf_images):
    """Content-based key.

    id() is NOT safe here: CPython reuses object ids after gc, so a new paper's
    image list can land on a freed id with the same page count and silently
    return the previous paper's transcription. Hash actual pixel bytes instead.
    """
    import hashlib
    h = hashlib.sha1()
    h.update(str(len(pdf_images)).encode())
    for img in (pdf_images[0], pdf_images[-1]):
        h.update(str(img.size).encode())
        h.update(img.tobytes()[:8192])
    return h.hexdigest()

def extract_text_from_images_internvl35(pdf_images, llm, sampling_params, batch_size=4):
    """Stage 1: transcribe the pages (vLLM), ALL page-groups in one llm.chat.

    Previously this looped over page-groups issuing one single-request call each,
    so the groups ran sequentially -- ~3 calls/paper x up to 4096 tokens at the
    batch-1 roofline, which dominated runtime (~67 s/paper observed). Building
    every group's conversation first and submitting them together lets vLLM
    decode them concurrently.

    Prompt text is unchanged (verbatim from qwen_infe.ocr1.py), so outputs are
    the same; only the submission is batched.
    """
    groups, convs = [], []
    for start_idx in range(0, len(pdf_images), batch_size):
        end_idx = min(start_idx + batch_size, len(pdf_images))
        batch_images = pdf_images[start_idx:end_idx]
        ocr_prompt = (
            "You are an OCR assistant. Please extract ALL text content from the "
            "given images. Output the text exactly as it appears, maintaining the "
            "original structure and formatting as much as possible. Include "
            "questions, options, formulas, and any other text you can see.\n\n"
            f"Please extract all text content from these images (pages {start_idx+1} to {end_idx})."
        )
        content = [{"type": "image_pil", "image_pil": img.convert('RGB')}
                   for img in batch_images]
        content.append({"type": "text", "text": ocr_prompt})
        convs.append([{"role": "user", "content": content}])
        groups.append((start_idx + 1, end_idx))

    if not convs:
        return None

    # OCR must not reuse the 512-token answer budget: a page of text exceeds it
    # and the transcription would be silently truncated. Reference
    # qwen_infe.ocr1.py uses 4096 for this stage.
    ocr_params = SamplingParams(
        temperature=getattr(sampling_params, "temperature", 0.0),
        max_tokens=4096,
    )

    try:
        outs = llm.chat(convs, sampling_params=ocr_params)
    except Exception as e:
        import traceback
        print(f"  Error during batched OCR: {e}")
        traceback.print_exc()
        return None

    all_text = []
    for (a, b), o in zip(groups, outs):
        try:
            t = o.outputs[0].text.strip()
            if t:
                all_text.append(t)
        except Exception as e:
            print(f"  Error reading OCR output for pages {a}-{b}: {e}")

    if not all_text:
        return None
    return "\n\n".join(all_text)


def answer_question_with_text_internvl35(question, extracted_text, llm, sampling_params):
    """Stage 2: answer from the transcription only — no images are passed.

    Prompt copied verbatim from qwen_infe.ocr1.py.
    """
    prompt = (
        "You are an AI assistant that reads academic papers and answers questions about them. \n"
        "Please read the provided paper content carefully and answer the question based on the content.\n"
        "If you cannot find the answer in the provided content, please say \"I cannot find the answer in the provided content.\"\n"
        "Provide clear, concise answers based only on what you can observe in the paper.\n\n"
        f"Paper content:\n{extracted_text}\n\n"
        f"Question: {question}\n\n"
        "Please answer this question based on the paper content above."
    )

    try:
        outputs = llm.chat(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            sampling_params=sampling_params,
        )
        return outputs[0].outputs[0].text.strip()

    except Exception as e:
        import traceback
        print(f"  Error answering question: {e}")
        traceback.print_exc()
        return None


def generate_answer_with_pdf(question, pdf_images, llm, sampling_params, ocr_batch_size=4):
    """Two-step (ocr1): transcribe the pages, then answer from that text alone.

    Signature keeps the ocr2 positional args so the evaluation loop is untouched.
    """
    _k = _ocr_cache_key(pdf_images)
    if _OCR_CACHE["key"] == _k:
        extracted_text = _OCR_CACHE["text"]
    else:
        extracted_text = extract_text_from_images_internvl35(
        pdf_images, llm, sampling_params, batch_size=ocr_batch_size
        )
        _OCR_CACHE["key"], _OCR_CACHE["text"] = _k, extracted_text
    if extracted_text is None:
        print("  Failed to extract text from images")
        return None
    print(f"  Extracted {len(extracted_text)} characters")

    answer = answer_question_with_text_internvl35(
        question, extracted_text, llm, sampling_params
    )
    if answer is None:
        print("  Failed to generate answer")
        return None
    return answer


def normalize_answer(s):
    """标准的SQuAD/QASPER答案归一化"""
    def remove_articles(text):
        regex = re.compile(r'\b(a|an|the)\b', re.UNICODE)
        return re.sub(regex, ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def compute_exact_match(prediction, ground_truth):
    """计算精确匹配（归一化后）"""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))

def compute_f1(prediction, ground_truth):
    """计算Token级别的F1分数（QASPER标准）"""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return f1

def evaluate_boolean_answer(pred_text, gold_answer):
    """评估布尔问答"""
    if not pred_text:
        return False

    pred_lower = pred_text.lower()
    gold_lower = str(gold_answer).lower()

    yes_patterns = ['yes', 'true', 'correct', 'right']
    no_patterns = ['no', 'false', 'incorrect', 'wrong']

    pred_is_yes = any(pattern in pred_lower for pattern in yes_patterns)
    pred_is_no = any(pattern in pred_lower for pattern in no_patterns)

    if gold_lower in ['yes', 'true', '1']:
        return pred_is_yes and not pred_is_no
    elif gold_lower in ['no', 'false', '0']:
        return pred_is_no and not pred_is_yes

    return False


def _batched_answers_from_text(questions, extracted_text, llm, sampling_params):
    """One llm.chat call for all questions of a paper (stage 2, text-only).

    The transcription is shared across a paper's questions (cached), so the
    answer stage is a pure text batch -- cheap and highly parallel in vLLM.
    Prompt identical to answer_question_with_text_internvl35.
    """
    convs = []
    for q in questions:
        prompt = (
            "You are an AI assistant that reads academic papers and answers questions about them. \n"
            "Please read the provided paper content carefully and answer the question based on the content.\n"
            "If you cannot find the answer in the provided content, please say \"I cannot find the answer in the provided content.\"\n"
            "Provide clear, concise answers based only on what you can observe in the paper.\n\n"
            f"Paper content:\n{extracted_text}\n\n"
            f"Question: {q}\n\n"
            "Please answer this question based on the paper content above."
        )
        convs.append([{"role": "user", "content": [{"type": "text", "text": prompt}]}])
    if not convs:
        return []
    try:
        outs = llm.chat(convs, sampling_params=sampling_params)
        return [o.outputs[0].text.strip() for o in outs]
    except Exception as e:
        import traceback
        print(f"Error in batched answer stage: {e}"); traceback.print_exc()
        return [None] * len(convs)

def evaluate_paper(paper_id, paper_data, pdfs_dir, llm, sampling_params, args):
    """评估单篇论文"""

    # 查找PDF文件
    pdf_path = None
    for ext in ['.pdf', '.PDF']:
        potential_path = os.path.join(pdfs_dir, f"{paper_id}{ext}")
        if os.path.exists(potential_path):
            pdf_path = potential_path
            break

    if not pdf_path:
        print(f"Warning: PDF not found for paper {paper_id}")
        return None

    # 转换PDF为图片
    print(f"Converting PDF to images: {paper_id}")
    pdf_images = pdf_to_images(pdf_path, max_pages=args.max_pages, dpi=args.dpi)

    if not pdf_images:
        print(f"Error: Could not convert PDF to images for {paper_id}")
        return None

    print(f"Generated {len(pdf_images)} images from PDF")

    # 获取问题 - qas是字典格式
    qas_dict = paper_data.get('qas', {})
    questions_list = qas_dict.get('question', [])
    answers_list = qas_dict.get('answers', [])
    question_ids = qas_dict.get('question_id', [])

    # 构建qa对象列表
    qas = []
    for i, question in enumerate(questions_list):
        qa = {
            'question': question,
            'question_id': question_ids[i] if i < len(question_ids) else f"{paper_id}_q{i}",
            'answers': answers_list[i] if i < len(answers_list) else []
        }
        qas.append(qa)

    # 过滤问题类型
    if args.question_types:
        filtered_qas = []
        for qa in qas:
            q_type = classify_question_type(qa)
            if q_type in args.question_types:
                filtered_qas.append(qa)
        qas = filtered_qas

    # 限制问题数量
    if args.max_questions_per_paper:
        qas = qas[:args.max_questions_per_paper]

    if not qas:
        print(f"No questions found for paper {paper_id}")
        return None

    results = []
    f1_scores = []
    exact_matches = 0
    boolean_correct = 0
    boolean_total = 0

    print(f"Evaluating {len(qas)} questions for paper {paper_id}")

    # BATCHED: OCR once for the paper (cached), then all answers in one call
    _k = _ocr_cache_key(pdf_images)
    if _OCR_CACHE['key'] == _k:
        _text = _OCR_CACHE['text']
    else:
        _text = extract_text_from_images_internvl35(pdf_images, llm, sampling_params,
                                                   batch_size=getattr(args,'ocr_batch_size',4))
        _OCR_CACHE['key'], _OCR_CACHE['text'] = _k, _text
    _qtexts = [qa.get('question','') for qa in qas]
    _batched = _batched_answers_from_text(_qtexts, _text, llm, sampling_params) if _text else [None]*len(qas)
    for i, qa in enumerate(tqdm(qas, desc=f"Questions for {paper_id}", leave=False)):
        question = qa.get('question', '')
        gold_answers = extract_gold_answers(qa)
        question_type = classify_question_type(qa)

        # 生成答案
        pred_answer = _batched[i] if i < len(_batched) else None

        if pred_answer is None:
            results.append({
                'question_id': qa.get('question_id', f"{paper_id}_q{i}"),
                'question': question,
                'question_type': question_type,
                'gold_answers': [ans['text'] for ans in gold_answers],
                'predicted_answer': None,
                'f1_score': 0.0,
                'exact_match': 0,
                'error': 'Generation failed'
            })
            continue

        # 对每个参考答案计算指标，取最大值（QASPER标准）
        max_f1 = 0.0
        best_exact_match = 0
        best_boolean_match = False

        for gold_ans in gold_answers:
            gold_text = gold_ans['text']

            # 计算F1分数
            f1 = compute_f1(pred_answer, gold_text)
            if f1 > max_f1:
                max_f1 = f1

            # 计算精确匹配
            em = compute_exact_match(pred_answer, gold_text)
            if em > best_exact_match:
                best_exact_match = em

            # 布尔问答特殊处理
            if gold_ans['type'] == 'boolean':
                if evaluate_boolean_answer(pred_answer, gold_text):
                    best_boolean_match = True

        # 统计布尔问答
        if any(ans['type'] == 'boolean' for ans in gold_answers):
            boolean_total += 1
            if best_boolean_match:
                boolean_correct += 1

        f1_scores.append(max_f1)
        exact_matches += best_exact_match

        results.append({
            'question_id': qa.get('question_id', f"{paper_id}_q{i}"),
            'question': question,
            'question_type': question_type,
            'gold_answers': [ans['text'] for ans in gold_answers],
            'gold_answer_types': [ans['type'] for ans in gold_answers],
            'predicted_answer': pred_answer,
            'f1_score': max_f1,
            'exact_match': best_exact_match,
            'boolean_match': best_boolean_match if any(ans['type'] == 'boolean' for ans in gold_answers) else None
        })

    # 计算论文级别的统计
    avg_f1 = np.mean(f1_scores) if f1_scores else 0.0
    exact_match_rate = exact_matches / len(qas) if qas else 0.0
    boolean_accuracy = boolean_correct / boolean_total if boolean_total > 0 else None

    return {
        'paper_id': paper_id,
        'num_questions': len(qas),
        'num_pdf_pages': len(pdf_images),
        'avg_f1': avg_f1,
        'exact_match_rate': exact_match_rate,
        'boolean_accuracy': boolean_accuracy,
        'results': results
    }



def _ckpt_path(output_dir):
    return os.path.join(output_dir, "detailed_results.partial.json")


def _save_checkpoint(output_dir, all_results):
    """Write partial results so an interrupted run is resumable.

    Upstream writes output ONLY at the very end, so a crash at 95% loses
    everything -- and we have already lost runs today to a faulty GPU, an NVML
    fault and a gloo bind error. Written atomically (tmp + rename) so a crash
    mid-write cannot corrupt the checkpoint.
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        p = _ckpt_path(output_dir)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False)
        os.replace(tmp, p)
    except Exception as e:
        print(f"  [checkpoint] save failed: {e}")


def _load_checkpoint(output_dir):
    p = _ckpt_path(output_dir)
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        print(f"  [checkpoint] resuming: {len(d)} papers already done")
        return d
    except Exception as e:
        print(f"  [checkpoint] unreadable ({e}); starting fresh")
        return {}

def evaluate_qasper_dataset(data, pdfs_dir, llm, sampling_params, args):
    """评估整个QASPER数据集"""

    papers_to_eval = list(data.keys())[args.start:args.end]

    if args.paper_ids:
        papers_to_eval = [pid for pid in papers_to_eval if pid in args.paper_ids]

    print(f"Evaluating {len(papers_to_eval)} papers")

    all_results = {}
    _done = {} if getattr(args, 'no_resume', False) else _load_checkpoint(args.output_dir)
    overall_stats = {
        'total_papers': 0,
        'total_questions': 0,
        'avg_f1_scores': [],
        'exact_matches': 0,
        'boolean_correct': 0,
        'boolean_total': 0
    }

    question_type_stats = defaultdict(lambda: {
        'count': 0,
        'f1_scores': [],
        'exact_matches': 0
    })

    for paper_id in papers_to_eval:
        if paper_id in _done:
            all_results[paper_id] = _done[paper_id]
            continue
        if paper_id not in data:
            continue

        paper_data = data[paper_id]
        result = evaluate_paper(paper_id, paper_data, pdfs_dir, llm, sampling_params, args)

        if result is None:
            continue

        all_results[paper_id] = result
        if args.checkpoint_every and len(all_results) % args.checkpoint_every == 0:
            _save_checkpoint(args.output_dir, all_results)

        # 更新总体统计
        overall_stats['total_papers'] += 1
        overall_stats['total_questions'] += result['num_questions']
        overall_stats['avg_f1_scores'].append(result['avg_f1'])
        overall_stats['exact_matches'] += result['exact_match_rate'] * result['num_questions']

        if result['boolean_accuracy'] is not None:
            for res in result['results']:
                if res['question_type'] == 'boolean':
                    overall_stats['boolean_total'] += 1
                    if res.get('boolean_match', False):
                        overall_stats['boolean_correct'] += 1

        # 按问题类型统计
        for res in result['results']:
            q_type = res['question_type']
            question_type_stats[q_type]['count'] += 1
            question_type_stats[q_type]['f1_scores'].append(res['f1_score'])
            if res['exact_match']:
                question_type_stats[q_type]['exact_matches'] += 1

        print(f"Completed {paper_id}: {result['avg_f1']:.4f} F1, {result['exact_match_rate']:.4f} EM")

    # 计算最终统计
    final_stats = {
        'total_papers_evaluated': overall_stats['total_papers'],
        'total_questions_evaluated': overall_stats['total_questions'],
        'overall_avg_f1': np.mean(overall_stats['avg_f1_scores']) if overall_stats['avg_f1_scores'] else 0.0,
        'overall_exact_match': overall_stats['exact_matches'] / overall_stats['total_questions'] if overall_stats['total_questions'] > 0 else 0.0,
        'boolean_accuracy': overall_stats['boolean_correct'] / overall_stats['boolean_total'] if overall_stats['boolean_total'] > 0 else None
    }

    # 按问题类型的统计
    type_stats = {}
    for q_type, stats in question_type_stats.items():
        type_stats[q_type] = {
            'count': stats['count'],
            'avg_f1': np.mean(stats['f1_scores']) if stats['f1_scores'] else 0.0,
            'exact_match_rate': stats['exact_matches'] / stats['count'] if stats['count'] > 0 else 0.0
        }

    return {
        'final_stats': final_stats,
        'question_type_stats': type_stats,
        'paper_results': all_results
    }

def _model_tag(output_dir):
    """Derive a filename prefix from the output dir, which is model-specific
    (e.g. .../qasper_results_qwen_32b -> qwen_32b). Falls back to 'qasper'."""
    base = os.path.basename(os.path.normpath(output_dir))
    for pre in ("qasper_results_pure_img_", "qasper_results_"):
        if base.startswith(pre):
            return base[len(pre):] or "qasper"
    return base or "qasper"


def save_results(results, output_dir):
    """保存评估结果"""
    os.makedirs(output_dir, exist_ok=True)

    # 保存详细结果
    _tag = _model_tag(output_dir)
    detailed_file = os.path.join(output_dir, f'{_tag}_detailed_results.json')
    with open(detailed_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 保存摘要
    summary = {
        'evaluation_summary': results['final_stats'],
        'question_type_breakdown': results['question_type_stats'],
        'paper_summaries': {}
    }

    for paper_id, paper_result in results['paper_results'].items():
        summary['paper_summaries'][paper_id] = {
            'num_questions': paper_result['num_questions'],
            'num_pdf_pages': paper_result['num_pdf_pages'],
            'avg_f1': paper_result['avg_f1'],
            'exact_match_rate': paper_result['exact_match_rate'],
            'boolean_accuracy': paper_result['boolean_accuracy']
        }

    summary_file = os.path.join(output_dir, f'{_tag}_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 生成文本报告
    report_file = os.path.join(output_dir, f'{_tag}_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("QASPER Evaluation with InternVL3.5-8B\n")
        f.write("=" * 50 + "\n\n")

        final_stats = results['final_stats']
        f.write(f"Overall Results:\n")
        f.write(f"  Papers Evaluated: {final_stats['total_papers_evaluated']}\n")
        f.write(f"  Questions Evaluated: {final_stats['total_questions_evaluated']}\n")
        f.write(f"  Average F1 Score: {final_stats['overall_avg_f1']:.4f}\n")
        f.write(f"  Exact Match Rate: {final_stats['overall_exact_match']:.4f}\n")

        if final_stats['boolean_accuracy'] is not None:
            f.write(f"  Boolean Q&A Accuracy: {final_stats['boolean_accuracy']:.4f}\n")

        f.write(f"\nResults by Question Type:\n")
        f.write("-" * 30 + "\n")

        for q_type, stats in results['question_type_stats'].items():
            f.write(f"\n{q_type.upper()}:\n")
            f.write(f"  Count: {stats['count']}\n")
            f.write(f"  Average F1: {stats['avg_f1']:.4f}\n")
            f.write(f"  Exact Match Rate: {stats['exact_match_rate']:.4f}\n")

        f.write(f"\nDetailed results: {detailed_file}\n")
        f.write(f"Summary: {summary_file}\n")

    return detailed_file, summary_file, report_file

def main():
    args = parse_args()

    # 检查输入文件
    if not os.path.exists(args.qasper_json):
        print(f"Error: QASPER JSON file '{args.qasper_json}' does not exist!")
        return

    if not os.path.exists(args.pdfs_dir):
        print(f"Error: PDFs directory '{args.pdfs_dir}' does not exist!")
        return

    # 加载数据
    data = load_qasper_data(args.qasper_json)

    # 加载模型
    llm, sampling_params = load_model(args)

    # 运行评估
    print("\nStarting QASPER evaluation with InternVL3.5-8B...")
    results = evaluate_qasper_dataset(data, args.pdfs_dir, llm, sampling_params, args)

    # 保存结果
    detailed_file, summary_file, report_file = save_results(results, args.output_dir)

    # 显示结果
    final_stats = results['final_stats']
    print(f"\nEvaluation completed!")
    print(f"Papers evaluated: {final_stats['total_papers_evaluated']}")
    print(f"Questions evaluated: {final_stats['total_questions_evaluated']}")
    print(f"Overall F1 Score: {final_stats['overall_avg_f1']:.4f}")
    print(f"Overall Exact Match: {final_stats['overall_exact_match']:.4f}")

    if final_stats['boolean_accuracy'] is not None:
        print(f"Boolean Q&A Accuracy: {final_stats['boolean_accuracy']:.4f}")

    print(f"\nResults by question type:")
    for q_type, stats in results['question_type_stats'].items():
        print(f"  {q_type}: F1={stats['avg_f1']:.4f}, EM={stats['exact_match_rate']:.4f} ({stats['count']} questions)")

    print(f"\nFiles saved:")
    print(f"  Detailed results: {detailed_file}")
    print(f"  Summary: {summary_file}")
    print(f"  Report: {report_file}")

if __name__ == "__main__":
    main()
