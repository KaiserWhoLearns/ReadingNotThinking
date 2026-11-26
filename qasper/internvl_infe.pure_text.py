"""
QASPER文本推理+评估（基于paragraphs）- InternVL3-8B版本
直接使用数据集中的paragraphs文本，不使用PDF
python internvl3_pure_text.py --qasper_json dummy_data/qasper_data/qasper_test.json --output_dir pure_text_result
"""
import torch
from transformers import AutoTokenizer, AutoModel
import os
import json
from tqdm import tqdm
import argparse
import re
import string
from collections import defaultdict, Counter
import numpy as np

# Set cache directories
os.environ.setdefault("TRANSFORMERS_CACHE", "./hf_cache")
os.environ.setdefault("HF_HOME", "./hf_cache")

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate QASPER using text from paragraphs with InternVL3-8B')
    
    parser.add_argument('--qasper_json', type=str, required=True,
                        help='Path to QASPER dataset JSON file')
    parser.add_argument('--output_dir', type=str, default="./qasper_results",
                        help='Directory to save results')
    parser.add_argument('--model_name', type=str, default='OpenGVLab/InternVL3-8B',
                        help='Model name or path')
    parser.add_argument('--max_context_length', type=int, default=8000,
                        help='Maximum context length in characters')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for processing')
    parser.add_argument('--start', type=int, default=0,
                        help='Start index for processing')
    parser.add_argument('--end', type=int, default=None,
                        help='End index for processing')
    parser.add_argument('--paper_ids', type=str, nargs='*',
                        help='Specific paper IDs to evaluate')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU ID to use')
    parser.add_argument('--max_new_tokens', type=int, default=512,
                        help='Maximum new tokens to generate')
    
    return parser.parse_args()

def load_qasper_data(json_file):
    """加载QASPER数据集"""
    print(f"Loading QASPER data from {json_file}...")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} papers")
    
    # 统计信息
    total_questions = 0
    for paper_id, paper_data in data.items():
        qas_dict = paper_data.get('qas', {})
        questions = qas_dict.get('question', [])
        total_questions += len(questions)
    
    print(f"Total questions: {total_questions}")
    
    return data

def extract_paper_text(full_text):
    """从full_text的paragraphs中提取论文文本"""
    if not isinstance(full_text, dict):
        return ""
    
    paragraphs = full_text.get('paragraphs', [])
    section_names = full_text.get('section_name', [])
    
    text_parts = []
    
    for section_name, section_paragraphs in zip(section_names, paragraphs):
        if section_name:
            text_parts.append(f"\n## {section_name}\n")
        
        for para in section_paragraphs:
            if para and para.strip():
                text_parts.append(para.strip())
    
    return '\n\n'.join(text_parts)

def truncate_context(context, max_length=8000):
    """截断过长的上下文"""
    if len(context) <= max_length:
        return context
    
    # 智能截断：保留开头和结尾
    half_length = max_length // 2
    return context[:half_length] + "\n\n[... middle content truncated ...]\n\n" + context[-half_length:]

def extract_gold_answers(qa):
    """提取参考答案"""
    if not isinstance(qa, dict):
        return []
    
    answers_data = qa.get('answers', {})
    if not isinstance(answers_data, dict):
        return []
    
    answer_list = answers_data.get('answer', [])
    if not answer_list:
        return []
    
    gold_answers = []
    
    for ans_item in answer_list:
        if not isinstance(ans_item, dict):
            continue
        
        if ans_item.get('unanswerable', False):
            gold_answers.append('Unanswerable')
            continue
        
        answer_text = None
        
        if ans_item.get('free_form_answer'):
            answer_text = ans_item['free_form_answer']
        elif ans_item.get('extractive_spans'):
            spans = ans_item['extractive_spans']
            if isinstance(spans, list) and spans:
                answer_text = ' '.join(str(s) for s in spans)
        elif ans_item.get('yes_no') is not None:
            answer_text = 'yes' if ans_item['yes_no'] else 'no'
        
        if answer_text:
            gold_answers.append(answer_text)
    
    return list(set(gold_answers))

def load_model(model_name, gpu_id=0):
    """加载InternVL3-8B模型"""
    print(f"Loading InternVL3-8B model: {model_name}")
    
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    dir_path = os.environ.get("HF_HOME", "./hf_cache")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        cache_dir=dir_path
    )
    
    # 加载模型
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map=device,
        cache_dir=dir_path
    )
    
    # Set model to eval mode
    model.eval()
    
    # Initialize img_context_token_id for text-only generation compatibility
    if not hasattr(model, 'img_context_token_id') or model.img_context_token_id is None:
        if hasattr(tokenizer, 'img_context_token'):
            model.img_context_token_id = tokenizer.convert_tokens_to_ids(tokenizer.img_context_token)
        elif '<IMG_CONTEXT>' in tokenizer.get_vocab():
            model.img_context_token_id = tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
        else:
            model.img_context_token_id = tokenizer.unk_token_id
            print("Warning: img_context_token_id not found, using unk_token_id as fallback")
    
    print(f"Model loaded on {device}")
    
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
        reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3
        print(f"GPU {gpu_id} Memory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved")
    
    return model, tokenizer, device

def generate_answer(question, paper_text, model, tokenizer, device, max_new_tokens=512):
    """使用InternVL3生成答案（纯文本模式）"""
    
    prompt = f"""You are an AI assistant that reads academic papers and answers questions about them.

Paper content:
{paper_text}

Question: {question}

Please provide a clear and concise answer based on the paper content above. If the answer cannot be found in the paper, say "Unanswerable".

Answer:"""
    
    try:
        # InternVL3的文本生成配置
        generation_config = dict(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            num_beams=1
        )
        
        # 使用chat方法进行纯文本推理（不传入图像）
        with torch.no_grad():
            response = model.chat(
                tokenizer,
                None,  # 不使用图像，传入None
                prompt,
                generation_config
            )
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return response.strip()
    
    except Exception as e:
        import traceback
        print(f"Error generating answer: {e}")
        print("Full traceback:")
        traceback.print_exc()
        return None

def normalize_answer(s):
    """标准化答案"""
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

def compute_f1(prediction, ground_truth):
    """计算F1分数"""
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

def compute_exact_match(prediction, ground_truth):
    """计算精确匹配"""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))

def evaluate_paper(paper_id, paper_data, model, tokenizer, device, args):
    """评估单篇论文"""
    
    # 提取论文文本
    full_text = paper_data.get('full_text', {})
    paper_text = extract_paper_text(full_text)
    paper_text = truncate_context(paper_text, args.max_context_length)
    
    if not paper_text or len(paper_text.strip()) == 0:
        print(f"Warning: No text content found for paper {paper_id}")
        return None
    
    # 获取问题
    qas_dict = paper_data.get('qas', {})
    questions_list = qas_dict.get('question', [])
    answers_list = qas_dict.get('answers', [])
    question_ids = qas_dict.get('question_id', [])
    
    # 构建qa对象
    qas = []
    for i, question in enumerate(questions_list):
        qa = {
            'question': question,
            'question_id': question_ids[i] if i < len(question_ids) else f"{paper_id}_q{i}",
            'answers': answers_list[i] if i < len(answers_list) else {}
        }
        qas.append(qa)
    
    if not qas:
        print(f"No questions found for paper {paper_id}")
        return None
    
    results = []
    f1_scores = []
    exact_matches = 0
    
    print(f"Evaluating {len(qas)} questions for paper {paper_id}")
    
    for i, qa in enumerate(tqdm(qas, desc=f"Questions for {paper_id}", leave=False)):
        question = qa['question']
        gold_answers = extract_gold_answers(qa)
        
        # 生成答案
        pred_answer = generate_answer(
            question, 
            paper_text, 
            model, 
            tokenizer, 
            device,
            max_new_tokens=args.max_new_tokens
        )
        
        if pred_answer is None:
            results.append({
                'question_id': qa['question_id'],
                'question': question,
                'gold_answers': gold_answers,
                'predicted_answer': None,
                'f1_score': 0.0,
                'exact_match': 0,
                'error': 'Generation failed'
            })
            continue
        
        # 计算指标（对每个参考答案取最大值）
        max_f1 = 0.0
        best_em = 0
        
        for gold_ans in gold_answers:
            f1 = compute_f1(pred_answer, gold_ans)
            em = compute_exact_match(pred_answer, gold_ans)
            
            if f1 > max_f1:
                max_f1 = f1
            if em > best_em:
                best_em = em
        
        f1_scores.append(max_f1)
        exact_matches += best_em
        
        results.append({
            'question_id': qa['question_id'],
            'question': question,
            'gold_answers': gold_answers,
            'predicted_answer': pred_answer,
            'f1_score': max_f1,
            'exact_match': best_em
        })
    
    # 论文级统计
    avg_f1 = np.mean(f1_scores) if f1_scores else 0.0
    exact_match_rate = exact_matches / len(qas) if qas else 0.0
    
    return {
        'paper_id': paper_id,
        'num_questions': len(qas),
        'avg_f1': avg_f1,
        'exact_match_rate': exact_match_rate,
        'results': results
    }

def evaluate_dataset(data, model, tokenizer, device, args):
    """评估整个数据集"""
    
    papers_to_eval = list(data.keys())[args.start:args.end]
    
    if args.paper_ids:
        papers_to_eval = [pid for pid in papers_to_eval if pid in args.paper_ids]
    
    print(f"Evaluating {len(papers_to_eval)} papers")
    
    all_results = {}
    overall_stats = {
        'total_papers': 0,
        'total_questions': 0,
        'f1_scores': [],
        'exact_matches': 0
    }
    
    for paper_id in papers_to_eval:
        if paper_id not in data:
            continue
        
        paper_data = data[paper_id]
        result = evaluate_paper(paper_id, paper_data, model, tokenizer, device, args)
        
        if result is None:
            continue
        
        all_results[paper_id] = result
        
        overall_stats['total_papers'] += 1
        overall_stats['total_questions'] += result['num_questions']
        overall_stats['f1_scores'].append(result['avg_f1'])
        overall_stats['exact_matches'] += result['exact_match_rate'] * result['num_questions']
        
        print(f"Completed {paper_id}: F1={result['avg_f1']:.4f}, EM={result['exact_match_rate']:.4f}")
    
    # 计算最终统计
    final_stats = {
        'total_papers_evaluated': overall_stats['total_papers'],
        'total_questions_evaluated': overall_stats['total_questions'],
        'overall_avg_f1': np.mean(overall_stats['f1_scores']) if overall_stats['f1_scores'] else 0.0,
        'overall_exact_match': overall_stats['exact_matches'] / overall_stats['total_questions'] if overall_stats['total_questions'] > 0 else 0.0
    }
    
    return {
        'final_stats': final_stats,
        'paper_results': all_results
    }

def save_results(results, output_dir):
    """保存结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存详细结果
    detailed_file = os.path.join(output_dir, 'internvl3_text_detailed_results.json')
    with open(detailed_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 保存摘要
    summary_file = os.path.join(output_dir, 'internvl3_text_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(results['final_stats'], f, indent=2, ensure_ascii=False)
    
    # 生成报告
    report_file = os.path.join(output_dir, 'internvl3_text_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("QASPER Text-based Evaluation with InternVL3-8B\n")
        f.write("=" * 50 + "\n\n")
        
        final_stats = results['final_stats']
        f.write(f"Overall Results:\n")
        f.write(f"  Papers Evaluated: {final_stats['total_papers_evaluated']}\n")
        f.write(f"  Questions Evaluated: {final_stats['total_questions_evaluated']}\n")
        f.write(f"  Average F1 Score: {final_stats['overall_avg_f1']:.4f}\n")
        f.write(f"  Exact Match Rate: {final_stats['overall_exact_match']:.4f}\n")
        
        f.write(f"\nDetailed results: {detailed_file}\n")
        f.write(f"Summary: {summary_file}\n")
    
    return detailed_file, summary_file, report_file

def main():
    args = parse_args()
    
    if not os.path.exists(args.qasper_json):
        print(f"Error: QASPER JSON file '{args.qasper_json}' does not exist!")
        return
    
    # 加载数据
    data = load_qasper_data(args.qasper_json)
    
    # 加载模型
    model, tokenizer, device = load_model(args.model_name, args.gpu_id)
    
    # 运行评估
    print("\nStarting QASPER evaluation with InternVL3-8B (text-based input)...")
    results = evaluate_dataset(data, model, tokenizer, device, args)
    
    # 保存结果
    detailed_file, summary_file, report_file = save_results(results, args.output_dir)
    
    # 显示结果
    final_stats = results['final_stats']
    print(f"\nEvaluation completed!")
    print(f"Papers evaluated: {final_stats['total_papers_evaluated']}")
    print(f"Questions evaluated: {final_stats['total_questions_evaluated']}")
    print(f"Overall F1 Score: {final_stats['overall_avg_f1']:.4f}")
    print(f"Overall Exact Match: {final_stats['overall_exact_match']:.4f}")
    
    print(f"\nFiles saved:")
    print(f"  Detailed results: {detailed_file}")
    print(f"  Summary: {summary_file}")
    print(f"  Report: {report_file}")

if __name__ == "__main__":
    main()