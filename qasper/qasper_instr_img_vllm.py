# Generic vLLM runner for the instr_img setting -- model chosen with --model_path.
# Derived from qwen3_infe.py; only model selection and output naming differ, so
# results stay comparable with the upstream cells.
# python qasper_instr_img_vllm.py --model_path Qwen/Qwen2.5-VL-32B-Instruct ...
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

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate QASPER dataset using Qwen3 with PDF input')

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

    # vLLM configuration
    parser.add_argument('--model_path', type=str, required=True,
                        help='HF model id served through vLLM')
    parser.add_argument('--tensor_parallel_size', type=int, default=2,
                        help='Number of GPUs for tensor parallelism')
    parser.add_argument('--max_model_len', type=int, default=32768,
                        help='Maximum model context length')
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
    """Load Qwen3-VL model using vLLM"""
    print("Loading Qwen3-VL model with vLLM...")
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,   # InternVL ships custom modeling code
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        limit_mm_per_prompt={"image": args.max_images_per_prompt},
    )
    sampling_params = SamplingParams(temperature=0.1, max_tokens=1024)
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

                if questions:
                    print(f"  First question: {questions[0][:80]}...")
                    if answers_list and len(answers_list) > 0:
                        first_answer_data = answers_list[0]
                        print(f"  First answer type: {type(first_answer_data)}")

                        # 检查实际结构
                        if isinstance(first_answer_data, dict):
                            print(f"  First answer keys: {list(first_answer_data.keys())}")
                            answer_field = first_answer_data.get('answer', [])
                            print(f"  'answer' field type: {type(answer_field)}")
                            print(f"  'answer' field length: {len(answer_field) if isinstance(answer_field, list) else 'N/A'}")
                            if isinstance(answer_field, list) and len(answer_field) > 0:
                                print(f"  First annotator answer keys: {list(answer_field[0].keys())}")
                        elif isinstance(first_answer_data, list):
                            print(f"  First answer length: {len(first_answer_data)}")
                            if len(first_answer_data) > 0:
                                print(f"  First annotator answer type: {type(first_answer_data[0])}")
                                if isinstance(first_answer_data[0], dict):
                                    print(f"  First annotator answer keys: {list(first_answer_data[0].keys())}")

    print(f"\nDataset statistics:")
    print(f"  Papers with QAs: {papers_with_qas}")
    print(f"  Total questions: {total_questions}")
    print(f"  Average questions per paper: {total_questions/papers_with_qas if papers_with_qas > 0 else 0:.2f}")

    print(f"\nQuestion types distribution:")
    for q_type, count in sorted(question_types.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total_questions * 100) if total_questions > 0 else 0
        print(f"  {q_type}: {count} ({percentage:.1f}%)")

    return data

def generate_answer_with_pdf(question, pdf_images, llm, sampling_params):
    """使用PDF图片生成答案"""

    system_prompt = """You are an AI assistant that reads academic papers and answers questions about them.
Please read the provided paper pages carefully and answer the question based on the content you can see.
If you cannot find the answer in the provided pages, please say "I cannot find the answer in the provided pages."
Provide clear, concise answers based only on what you can observe in the paper."""

    try:
        content = [{"type": "image_pil", "image_pil": img.convert('RGB')} for img in pdf_images]
        content.append({
            "type": "text",
            "text": f"Question: {question}\n\nPlease answer this question based on the content shown in the paper pages above."
        })

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]

        outputs = llm.chat(messages, sampling_params=sampling_params)
        return outputs[0].outputs[0].text.strip()

    except Exception as e:
        print(f"Error generating answer: {e}")
        return None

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


def _batched_answers(questions, pdf_images, llm, sampling_params, pure_img=False):
    """One llm.chat call for every question of a paper.

    Same prompt construction as generate_answer_with_pdf, just submitted
    together so vLLM can schedule them concurrently instead of one-at-a-time.
    """
    convs = []
    for q in questions:
        prompt_text = f"Question: {q}\n\nThese images contain a multiple choice question. Please use OCR to extract the question and all options carefully, and then answer this question based on the content shown in the paper pages above."
        content = [{"type": "image_pil", "image_pil": img.convert('RGB')} for img in pdf_images]
        content.append({"type": "text", "text": prompt_text})
        convs.append([{"role": "user", "content": content}])
    if not convs:
        return []
    try:
        outs = llm.chat(convs, sampling_params=sampling_params)
        return [o.outputs[0].text.strip() for o in outs]
    except Exception as e:
        import traceback
        print(f"Error in batched generation: {e}")
        traceback.print_exc()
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

    # BATCHED: submit all questions of this paper in one llm.chat call
    _qtexts = [qa.get('question', '') for qa in qas]
    _batched = _batched_answers(_qtexts, pdf_images, llm, sampling_params)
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


def evaluate_qasper_dataset(data, pdfs_dir, llm, sampling_params, args):
    """评估整个QASPER数据集"""

    papers_to_eval = list(data.keys())[args.start:args.end]

    if args.paper_ids:
        papers_to_eval = [pid for pid in papers_to_eval if pid in args.paper_ids]

    print(f"Evaluating {len(papers_to_eval)} papers")

    all_results = {}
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
        if paper_id not in data:
            continue

        paper_data = data[paper_id]
        result = evaluate_paper(paper_id, paper_data, pdfs_dir, llm, sampling_params, args)

        if result is None:
            continue

        all_results[paper_id] = result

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
    """Filename prefix from the (model-specific) output dir."""
    base = os.path.basename(os.path.normpath(output_dir))
    for pre in ("qasper_results_pure_img_", "qasper_results_"):
        if base.startswith(pre):
            return base[len(pre):] or "qasper"
    return base or "qasper"

def save_results(results, output_dir):
    """保存评估结果"""
    os.makedirs(output_dir, exist_ok=True)

    # 保存详细结果
    detailed_file = os.path.join(output_dir, f'{_model_tag(output_dir)}_detailed_results.json')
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

    summary_file = os.path.join(output_dir, f'{_model_tag(output_dir)}_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 生成文本报告
    report_file = os.path.join(output_dir, f'{_model_tag(output_dir)}_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("QASPER Multimodal Evaluation Results\n")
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
    print("\nStarting QASPER evaluation with multimodal PDF input...")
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
