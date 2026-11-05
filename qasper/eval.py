# python qasper_eval.py --input_file ./results/qasper_detailed_results.json --output_dir ./eval_results
"""
QASPER官方评估脚本
输入: *_detailed_results.json 文件
输出: 使用官方SQuAD式评估方法的准确结果
"""

import json
import argparse
import os
import re
import string
from collections import Counter, defaultdict
from typing import Dict, List, Any, Union
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate QASPER results using official metrics')
    
    parser.add_argument('--input_file', type=str, required=True,
                        help='Path to detailed results JSON file (*_detailed_results.json)')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='Directory to save evaluation results')
    parser.add_argument('--save_detailed', action='store_true',
                        help='Save detailed per-question results')
    parser.add_argument('--group_by_paper', action='store_true',
                        help='Also compute per-paper statistics')
    parser.add_argument('--question_types', type=str, nargs='*',
                        help='Filter evaluation by question types')
    
    return parser.parse_args()

def normalize_answer(s: str) -> str:
    """
    QASPER/SQuAD官方文本标准化方法
    """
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

def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """计算精确匹配分数"""
    if not prediction or not ground_truth:
        return float(prediction == ground_truth)
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))

def compute_f1_score(prediction: str, ground_truth: str) -> float:
    """计算官方F1分数"""
    if not prediction or not ground_truth:
        return float(prediction == ground_truth)
    
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    
    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return float(prediction_tokens == ground_truth_tokens)
    
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0.0
    
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: List[str]) -> float:
    """对多个标准答案取最高分"""
    if not ground_truths:
        return 0.0
    
    scores = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores.append(score)
    
    return max(scores)

def classify_question_type(question_data: Dict) -> str:
    """分类问题类型"""
    # 优先使用已有的分类
    if 'question_type' in question_data:
        return question_data['question_type']
    
    # 简单的规则分类
    question = question_data.get('question', '').lower()
    
    if any(word in question for word in ['is', 'are', 'does', 'do', 'can', 'will', 'would']):
        if any(word in question for word in ['yes', 'no', 'true', 'false']):
            return 'boolean'
    
    return 'extractive'

def load_results_file(file_path: str) -> Dict:
    """加载结果文件"""
    print(f"Loading results from: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 检测文件格式
    if 'paper_results' in data:
        # 新格式：包含paper_results的完整评估结果
        print("Detected format: Complete evaluation results")
        return data
    elif 'datasets' in data:
        # MMLU格式的结果
        print("Detected format: MMLU-style results")
        return data
    else:
        # 假设是单一数据集的结果
        print("Detected format: Single dataset results")
        return {'paper_results': data}

def extract_predictions_and_references(data: Dict) -> tuple:
    """从结果数据中提取预测和参考答案"""
    predictions = {}
    references = {}
    question_types = {}
    paper_mapping = {}
    
    if 'paper_results' in data:
        # QASPER格式
        for paper_id, paper_data in data['paper_results'].items():
            if 'results' in paper_data:
                for result in paper_data['results']:
                    qid = result.get('question_id', f"{paper_id}_{len(predictions)}")
                    
                    pred = result.get('predicted_answer', '')
                    gold = result.get('gold_answer', '')
                    q_type = result.get('question_type', 'extractive')
                    
                    # 处理预测答案
                    if pred is None:
                        pred = ""
                    
                    predictions[qid] = str(pred)
                    
                    # 处理标准答案（可能是列表）
                    if isinstance(gold, list):
                        references[qid] = [str(g) for g in gold]
                    else:
                        references[qid] = [str(gold)]
                    
                    question_types[qid] = q_type
                    paper_mapping[qid] = paper_id
    
    elif 'datasets' in data:
        # MMLU格式
        for dataset_name, dataset_data in data['datasets'].items():
            if 'results' in dataset_data:
                for result in dataset_data['results']:
                    qid = f"{dataset_name}_{result.get('index', len(predictions))}"
                    
                    pred = result.get('predicted_answer', '')
                    gold = result.get('correct_answer', '')
                    
                    if pred is None:
                        pred = ""
                    
                    predictions[qid] = str(pred)
                    references[qid] = [str(gold)]
                    question_types[qid] = 'multiple_choice'
                    paper_mapping[qid] = dataset_name
    
    print(f"Extracted {len(predictions)} predictions")
    print(f"Question type distribution: {Counter(question_types.values())}")
    
    return predictions, references, question_types, paper_mapping

def evaluate_predictions(predictions: Dict[str, str], 
                        references: Dict[str, List[str]],
                        question_types: Dict[str, str] = None,
                        paper_mapping: Dict[str, str] = None) -> Dict:
    """使用官方方法评估预测结果"""
    
    results = {
        'total_questions': 0,
        'exact_match_total': 0.0,
        'f1_total': 0.0,
        'by_type': defaultdict(lambda: {'count': 0, 'em_total': 0.0, 'f1_total': 0.0}),
        'by_paper': defaultdict(lambda: {'count': 0, 'em_total': 0.0, 'f1_total': 0.0}),
        'detailed_results': []
    }
    
    for qid, prediction in predictions.items():
        if qid not in references:
            print(f"Warning: {qid} not found in references")
            continue
        
        ground_truths = references[qid]
        q_type = question_types.get(qid, 'unknown') if question_types else 'unknown'
        paper_id = paper_mapping.get(qid, 'unknown') if paper_mapping else 'unknown'
        
        # 计算分数
        em_score = metric_max_over_ground_truths(compute_exact_match, prediction, ground_truths)
        f1_score = metric_max_over_ground_truths(compute_f1_score, prediction, ground_truths)
        
        # 更新总计
        results['total_questions'] += 1
        results['exact_match_total'] += em_score
        results['f1_total'] += f1_score
        
        # 按类型统计
        results['by_type'][q_type]['count'] += 1
        results['by_type'][q_type]['em_total'] += em_score
        results['by_type'][q_type]['f1_total'] += f1_score
        
        # 按论文统计
        results['by_paper'][paper_id]['count'] += 1
        results['by_paper'][paper_id]['em_total'] += em_score
        results['by_paper'][paper_id]['f1_total'] += f1_score
        
        # 保存详细结果
        results['detailed_results'].append({
            'question_id': qid,
            'paper_id': paper_id,
            'question_type': q_type,
            'prediction': prediction,
            'ground_truths': ground_truths,
            'exact_match': em_score,
            'f1': f1_score,
            'normalized_prediction': normalize_answer(prediction),
            'normalized_ground_truths': [normalize_answer(gt) for gt in ground_truths]
        })
    
    return results

def calculate_final_metrics(results: Dict) -> Dict:
    """计算最终指标"""
    total = results['total_questions']
    if total == 0:
        return {'exact_match': 0.0, 'f1': 0.0, 'total': 0}
    
    final_results = {
        'overall': {
            'exact_match': (results['exact_match_total'] / total) * 100.0,
            'f1': (results['f1_total'] / total) * 100.0,
            'total': total
        },
        'by_type': {},
        'by_paper': {}
    }
    
    # 按类型计算
    for q_type, stats in results['by_type'].items():
        if stats['count'] > 0:
            final_results['by_type'][q_type] = {
                'exact_match': (stats['em_total'] / stats['count']) * 100.0,
                'f1': (stats['f1_total'] / stats['count']) * 100.0,
                'count': stats['count']
            }
    
    # 按论文计算
    for paper_id, stats in results['by_paper'].items():
        if stats['count'] > 0:
            final_results['by_paper'][paper_id] = {
                'exact_match': (stats['em_total'] / stats['count']) * 100.0,
                'f1': (stats['f1_total'] / stats['count']) * 100.0,
                'count': stats['count']
            }
    
    return final_results

def save_results(results: Dict, output_dir: str, save_detailed: bool = False):
    """保存评估结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存主要结果
    main_results = {
        'evaluation_method': 'QASPER Official (SQuAD-style)',
        'overall': results['overall'],
        'by_type': dict(results['by_type']),
        'by_paper_summary': {
            'total_papers': len(results['by_paper']),
            'avg_exact_match': np.mean([p['exact_match'] for p in results['by_paper'].values()]),
            'avg_f1': np.mean([p['f1'] for p in results['by_paper'].values()]),
        }
    }
    
    main_file = os.path.join(output_dir, 'official_evaluation_results.json')
    with open(main_file, 'w', encoding='utf-8') as f:
        json.dump(main_results, f, indent=2, ensure_ascii=False)
    
    # 保存详细的按论文结果
    paper_file = os.path.join(output_dir, 'results_by_paper.json')
    with open(paper_file, 'w', encoding='utf-8') as f:
        json.dump(dict(results['by_paper']), f, indent=2, ensure_ascii=False)
    
    if save_detailed:
        # 保存每个问题的详细结果
        detailed_file = os.path.join(output_dir, 'detailed_question_results.json')
        with open(detailed_file, 'w', encoding='utf-8') as f:
            json.dump(results.get('detailed_results', []), f, indent=2, ensure_ascii=False)
    
    # 保存可读的报告
    report_file = os.path.join(output_dir, 'evaluation_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("QASPER Official Evaluation Results\n")
        f.write("=" * 50 + "\n\n")
        
        overall = results['overall']
        f.write(f"Overall Results:\n")
        f.write(f"  Exact Match: {overall['exact_match']:.2f}%\n")
        f.write(f"  F1 Score:    {overall['f1']:.2f}%\n")
        f.write(f"  Total Questions: {overall['total']}\n\n")
        
        if results['by_type']:
            f.write("Results by Question Type:\n")
            f.write("-" * 30 + "\n")
            for q_type, stats in sorted(results['by_type'].items()):
                f.write(f"{q_type.upper()}:\n")
                f.write(f"  Exact Match: {stats['exact_match']:.2f}%\n")
                f.write(f"  F1 Score:    {stats['f1']:.2f}%\n")
                f.write(f"  Questions:   {stats['count']}\n\n")
        
        # 论文统计摘要
        if results['by_paper']:
            paper_stats = results['by_paper']
            em_scores = [p['exact_match'] for p in paper_stats.values()]
            f1_scores = [p['f1'] for p in paper_stats.values()]
            
            f.write("Per-Paper Statistics Summary:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total Papers: {len(paper_stats)}\n")
            f.write(f"Average EM per Paper: {np.mean(em_scores):.2f}% (±{np.std(em_scores):.2f})\n")
            f.write(f"Average F1 per Paper: {np.mean(f1_scores):.2f}% (±{np.std(f1_scores):.2f})\n")
            f.write(f"Best Paper EM: {max(em_scores):.2f}%\n")
            f.write(f"Worst Paper EM: {min(em_scores):.2f}%\n")
            f.write(f"Best Paper F1: {max(f1_scores):.2f}%\n")
            f.write(f"Worst Paper F1: {min(f1_scores):.2f}%\n\n")
        
        f.write(f"Files generated:\n")
        f.write(f"  Main results: {main_file}\n")
        f.write(f"  By paper: {paper_file}\n")
        if save_detailed:
            f.write(f"  Detailed: {detailed_file}\n")
    
    return main_file, paper_file, report_file

def print_results(results: Dict):
    """打印格式化结果"""
    print("\n" + "=" * 60)
    print("QASPER OFFICIAL EVALUATION RESULTS")
    print("=" * 60)
    
    overall = results['overall']
    print(f"\nOverall Performance:")
    print(f"  Exact Match: {overall['exact_match']:.2f}%")
    print(f"  F1 Score:    {overall['f1']:.2f}%")
    print(f"  Total Questions: {overall['total']}")
    
    if results['by_type']:
        print(f"\nPerformance by Question Type:")
        print("-" * 40)
        for q_type, stats in sorted(results['by_type'].items()):
            print(f"  {q_type.upper():<15} EM: {stats['exact_match']:5.1f}%  F1: {stats['f1']:5.1f}%  ({stats['count']} questions)")
    
    if results['by_paper']:
        print(f"\nPer-Paper Statistics:")
        print("-" * 40)
        paper_stats = results['by_paper']
        em_scores = [p['exact_match'] for p in paper_stats.values()]
        f1_scores = [p['f1'] for p in paper_stats.values()]
        
        print(f"  Papers evaluated: {len(paper_stats)}")
        print(f"  Average EM: {np.mean(em_scores):.1f}% (±{np.std(em_scores):.1f})")
        print(f"  Average F1: {np.mean(f1_scores):.1f}% (±{np.std(f1_scores):.1f})")
        print(f"  Range EM: {min(em_scores):.1f}% - {max(em_scores):.1f}%")
        print(f"  Range F1: {min(f1_scores):.1f}% - {max(f1_scores):.1f}%")

def main():
    args = parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.input_file):
        print(f"Error: Input file '{args.input_file}' not found!")
        return
    
    print("QASPER Official Evaluation Script")
    print("Using SQuAD-style evaluation metrics")
    print("-" * 50)
    
    # 加载结果
    data = load_results_file(args.input_file)
    
    # 提取预测和参考答案
    predictions, references, question_types, paper_mapping = extract_predictions_and_references(data)
    
    if not predictions:
        print("Error: No predictions found in the input file!")
        return
    
    # 按问题类型过滤（如果指定）
    if args.question_types:
        filtered_predictions = {}
        filtered_references = {}
        filtered_question_types = {}
        filtered_paper_mapping = {}
        
        for qid, pred in predictions.items():
            q_type = question_types.get(qid, 'unknown')
            if q_type in args.question_types:
                filtered_predictions[qid] = pred
                filtered_references[qid] = references[qid]
                filtered_question_types[qid] = q_type
                filtered_paper_mapping[qid] = paper_mapping[qid]
        
        predictions = filtered_predictions
        references = filtered_references
        question_types = filtered_question_types
        paper_mapping = filtered_paper_mapping
        
        print(f"Filtered to {len(predictions)} questions of types: {args.question_types}")
    
    # 进行评估
    print("Evaluating using official QASPER/SQuAD metrics...")
    raw_results = evaluate_predictions(predictions, references, question_types, paper_mapping)
    
    # 计算最终指标
    final_results = calculate_final_metrics(raw_results)
    
    # 添加详细结果
    final_results['detailed_results'] = raw_results['detailed_results']
    
    # 打印结果
    print_results(final_results)
    
    # 保存结果
    main_file, paper_file, report_file = save_results(
        final_results, 
        args.output_dir, 
        args.save_detailed
    )
    
    print(f"\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Results saved to:")
    print(f"  📊 Main results: {main_file}")
    print(f"  📋 By paper: {paper_file}")
    print(f"  📄 Report: {report_file}")
    if args.save_detailed:
        print(f"  🔍 Detailed: {os.path.join(args.output_dir, 'detailed_question_results.json')}")

if __name__ == "__main__":
    main()