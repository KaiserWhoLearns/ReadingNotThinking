"""
QASPER文本推理+评估（基于paragraphs）- 使用OpenAI API
直接使用数据集中的paragraphs文本，不使用PDF
python text_input_gpt.py --qasper_json dummy_data/qasper_data/qasper_test.json --output_dir pure_text_result_gpt --api_key your_key
"""
# python gpt_pure_text.py  --qasper_json dummy_data/qasper_data/qasper_test.json --output_dir pure_text_result_gpt
import os
import json
from tqdm import tqdm
import argparse
import re
import string
from collections import defaultdict, Counter
import numpy as np
import requests
import time

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate QASPER using text from paragraphs with OpenAI API')
    
    parser.add_argument('--qasper_json', type=str, required=True,
                        help='Path to QASPER dataset JSON file')
    parser.add_argument('--output_dir', type=str, default="./qasper_results_gpt",
                        help='Directory to save results')
    parser.add_argument('--max_context_length', type=int, default=8000,
                        help='Maximum context length in characters')
    parser.add_argument('--start', type=int, default=0,
                        help='Start index for processing')
    parser.add_argument('--end', type=int, default=None,
                        help='End index for processing')
    parser.add_argument('--paper_ids', type=str, nargs='*',
                        help='Specific paper IDs to evaluate')
    
    # OpenAI API 配置
    parser.add_argument('--api_key', type=str, default=os.environ.get('OPENAI_API_KEY', ''),
                        help='OpenAI API key (or set OPENAI_API_KEY env var)')
    parser.add_argument('--model', type=str, default="gpt-5-2025-08-07",
                        choices=['gpt-4o', 'gpt-4o-mini', 'gpt-4-turbo', 'gpt-3.5-turbo', 'gpt-5'],
                        help='OpenAI model to use')
    parser.add_argument('--request_delay', type=float, default=1.0,
                        help='Delay between API requests (seconds)')
    parser.add_argument('--max_retries', type=int, default=3,
                        help='Maximum number of retries for failed requests')
    parser.add_argument('--timeout', type=int, default=60,
                        help='Request timeout in seconds')
    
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
        qas_data = paper_data.get('qas', [])
        
        # 处理字典或列表格式
        if isinstance(qas_data, dict):
            questions = qas_data.get('question', [])
            total_questions += len(questions)
        elif isinstance(qas_data, list):
            total_questions += len(qas_data)
    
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

def generate_answer_with_openai(question, paper_text, api_key, model, max_retries=3, timeout=60):
    """使用OpenAI API生成答案"""
    
    base_url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    # 构建prompt
    system_prompt = """You are an AI assistant that reads academic papers and answers questions about them.
Please provide clear and concise answers based on the paper content.
If the answer cannot be found in the paper, say "Unanswerable"."""
    
    user_prompt = f"""Paper content:
{paper_text}

Question: {question}

Please provide a clear and concise answer based on the paper content above.

Answer:"""
    
    # 构建API请求
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    }
    
    # 发送请求并重试
    for attempt in range(max_retries):
        try:
            response = requests.post(base_url, headers=headers, json=payload, timeout=timeout)
            
            if response.status_code == 200:
                result = response.json()
                answer = result['choices'][0]['message']['content'].strip()
                usage = result.get('usage', {})
                return answer, usage
            
            elif response.status_code == 429:  # Rate limit
                wait_time = 2 ** attempt
                print(f"Rate limit hit, waiting {wait_time}s")
                time.sleep(wait_time)
                continue
            
            else:
                print(f"API error {response.status_code}: {response.text}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    return None, None
                    
        except Exception as e:
            print(f"Request error: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None, None
    
    return None, None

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

def evaluate_paper(paper_id, paper_data, args, api_key):
    """评估单篇论文"""
    
    # 提取论文文本
    full_text = paper_data.get('full_text', {})
    paper_text = extract_paper_text(full_text)
    paper_text = truncate_context(paper_text, args.max_context_length)
    
    if not paper_text.strip():
        print(f"Warning: No text found for paper {paper_id}")
        return None
    
    # 获取问题 - 处理字典或列表格式
    qas_data = paper_data.get('qas', [])
    
    if isinstance(qas_data, dict):
        # 字典格式
        questions_list = qas_data.get('question', [])
        answers_list = qas_data.get('answers', [])
        question_ids = qas_data.get('question_id', [])
        
        qas = []
        for i, question in enumerate(questions_list):
            qa = {
                'question': question,
                'question_id': question_ids[i] if i < len(question_ids) else f"{paper_id}_q{i}",
                'answers': answers_list[i] if i < len(answers_list) else {}
            }
            qas.append(qa)
    
    elif isinstance(qas_data, list):
        # 列表格式
        qas = qas_data
        for i, qa in enumerate(qas):
            if 'question_id' not in qa:
                qa['question_id'] = f"{paper_id}_q{i}"
    else:
        print(f"Warning: Unexpected qas format for paper {paper_id}")
        return None
    
    if not qas:
        print(f"Warning: No questions found for paper {paper_id}")
        return None
    
    results = []
    f1_scores = []
    exact_matches = 0
    total_tokens = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    
    print(f"Evaluating {len(qas)} questions for paper {paper_id}")
    
    for qa in tqdm(qas, desc=f"Questions for {paper_id}", leave=False):
        question = qa.get('question', '')
        gold_answers = extract_gold_answers(qa)
        
        # 生成答案
        pred_answer, usage = generate_answer_with_openai(
            question, paper_text, api_key, args.model,
            max_retries=args.max_retries, timeout=args.timeout
        )
        
        # 更新token统计
        if usage:
            for key in total_tokens:
                total_tokens[key] += usage.get(key, 0)
        
        if pred_answer is None:
            results.append({
                'question_id': qa.get('question_id', ''),
                'question': question,
                'gold_answers': gold_answers,
                'predicted_answer': None,
                'f1_score': 0.0,
                'exact_match': 0,
                'error': 'Generation failed',
                'token_usage': usage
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
            'question_id': qa.get('question_id', ''),
            'question': question,
            'gold_answers': gold_answers,
            'predicted_answer': pred_answer,
            'f1_score': max_f1,
            'exact_match': best_em,
            'token_usage': usage
        })
        
        # API请求间隔
        time.sleep(args.request_delay)
    
    # 论文级统计
    avg_f1 = np.mean(f1_scores) if f1_scores else 0.0
    exact_match_rate = exact_matches / len(qas) if qas else 0.0
    
    return {
        'paper_id': paper_id,
        'num_questions': len(qas),
        'avg_f1': avg_f1,
        'exact_match_rate': exact_match_rate,
        'total_tokens': total_tokens,
        'results': results
    }

def evaluate_dataset(data, args, api_key):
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
        'exact_matches': 0,
        'total_tokens': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    }
    
    for paper_id in papers_to_eval:
        if paper_id not in data:
            continue
        
        paper_data = data[paper_id]
        result = evaluate_paper(paper_id, paper_data, args, api_key)
        
        if result is None:
            continue
        
        all_results[paper_id] = result
        
        overall_stats['total_papers'] += 1
        overall_stats['total_questions'] += result['num_questions']
        overall_stats['f1_scores'].append(result['avg_f1'])
        overall_stats['exact_matches'] += result['exact_match_rate'] * result['num_questions']
        
        # 更新token统计
        for key in overall_stats['total_tokens']:
            overall_stats['total_tokens'][key] += result['total_tokens'].get(key, 0)
        
        print(f"Completed {paper_id}: F1={result['avg_f1']:.4f}, EM={result['exact_match_rate']:.4f}")
    
    # 计算最终统计
    final_stats = {
        'model_used': args.model,
        'total_papers_evaluated': overall_stats['total_papers'],
        'total_questions_evaluated': overall_stats['total_questions'],
        'overall_avg_f1': np.mean(overall_stats['f1_scores']) if overall_stats['f1_scores'] else 0.0,
        'overall_exact_match': overall_stats['exact_matches'] / overall_stats['total_questions'] if overall_stats['total_questions'] > 0 else 0.0,
        'total_tokens_used': overall_stats['total_tokens']
    }
    
    return {
        'final_stats': final_stats,
        'paper_results': all_results
    }

def save_results(results, output_dir):
    """保存结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存详细结果
    detailed_file = os.path.join(output_dir, 'qasper_text_detailed_results.json')
    with open(detailed_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 保存摘要
    summary = {
        'model_used': results['final_stats'].get('model_used', 'unknown'),
        'evaluation_summary': results['final_stats'],
        'paper_summaries': {}
    }
    
    for paper_id, paper_result in results['paper_results'].items():
        summary['paper_summaries'][paper_id] = {
            'num_questions': paper_result['num_questions'],
            'avg_f1': paper_result['avg_f1'],
            'exact_match_rate': paper_result['exact_match_rate'],
            'tokens_used': paper_result['total_tokens']
        }
    
    summary_file = os.path.join(output_dir, 'qasper_text_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    # 生成报告
    report_file = os.path.join(output_dir, 'qasper_text_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("QASPER Text-based Evaluation Results (OpenAI API)\n")
        f.write("=" * 50 + "\n\n")
        
        final_stats = results['final_stats']
        f.write(f"Model Used: {final_stats.get('model_used', 'unknown')}\n")
        f.write(f"Papers Evaluated: {final_stats['total_papers_evaluated']}\n")
        f.write(f"Questions Evaluated: {final_stats['total_questions_evaluated']}\n")
        f.write(f"Average F1 Score: {final_stats['overall_avg_f1']:.4f}\n")
        f.write(f"Exact Match Rate: {final_stats['overall_exact_match']:.4f}\n")
        
        # Token使用统计
        tokens = final_stats['total_tokens_used']
        f.write(f"\nToken Usage:\n")
        f.write(f"  Prompt Tokens: {tokens['prompt_tokens']:,}\n")
        f.write(f"  Completion Tokens: {tokens['completion_tokens']:,}\n")
        f.write(f"  Total Tokens: {tokens['total_tokens']:,}\n")
        
        # 估算成本
        model = final_stats.get('model_used', 'gpt-4o')
        if model == 'gpt-4o':
            prompt_cost = tokens['prompt_tokens'] * 0.0025 / 1000
            completion_cost = tokens['completion_tokens'] * 0.01 / 1000
            total_cost = prompt_cost + completion_cost
            f.write(f"  Estimated Cost: ${total_cost:.2f}\n")
        elif model == 'gpt-4o-mini':
            prompt_cost = tokens['prompt_tokens'] * 0.00015 / 1000
            completion_cost = tokens['completion_tokens'] * 0.0006 / 1000
            total_cost = prompt_cost + completion_cost
            f.write(f"  Estimated Cost: ${total_cost:.2f}\n")
        
        f.write(f"\nDetailed results: {detailed_file}\n")
        f.write(f"Summary: {summary_file}\n")
    
    return detailed_file, summary_file, report_file

def main():
    args = parse_args()
    
    # 获取API key
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OpenAI API key not provided!")
        return
    
    if not os.path.exists(args.qasper_json):
        print(f"Error: QASPER JSON file '{args.qasper_json}' does not exist!")
        return
    
    # 加载数据
    data = load_qasper_data(args.qasper_json)
    
    # 运行评估
    print(f"\nStarting QASPER text-based evaluation with OpenAI {args.model}...")
    results = evaluate_dataset(data, args, api_key)
    
    # 保存结果
    detailed_file, summary_file, report_file = save_results(results, args.output_dir)
    
    # 显示结果
    final_stats = results['final_stats']
    print(f"\nEvaluation completed!")
    print(f"Model used: {final_stats.get('model_used', 'unknown')}")
    print(f"Papers evaluated: {final_stats['total_papers_evaluated']}")
    print(f"Questions evaluated: {final_stats['total_questions_evaluated']}")
    print(f"Overall F1 Score: {final_stats['overall_avg_f1']:.4f}")
    print(f"Overall Exact Match: {final_stats['overall_exact_match']:.4f}")
    
    tokens = final_stats['total_tokens_used']
    print(f"\nTotal tokens used: {tokens['total_tokens']:,}")
    print(f"  Prompt tokens: {tokens['prompt_tokens']:,}")
    print(f"  Completion tokens: {tokens['completion_tokens']:,}")
    
    print(f"\nFiles saved:")
    print(f"  Detailed results: {detailed_file}")
    print(f"  Summary: {summary_file}")
    print(f"  Report: {report_file}")

if __name__ == "__main__":
    main()