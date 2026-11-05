import os
import json
import argparse
from openai import OpenAI
from tqdm import tqdm
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

def load_json(file_path):
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

class FatalJudgeError(RuntimeError):
    """Billing/auth failure -- abort rather than record zeros."""


def evaluate_answer_with_gpt5(question, predicted_answer, gold_answers, client, model="gpt-4o", delay=0.0):
    """
    使用GPT-5评估预测答案的质量
    返回: (score, conversation_record)
      score: 1.0 / 0.5 / 0.0 / None
      conversation_record: dict with input messages and output
    """

    prompt = f"""You are a professional question-answer evaluation expert. Please evaluate the degree of match between the predicted answer and the standard answer.

Question: {question}

Standard answer (may have multiple):
{chr(10).join([f"- {ans}" for ans in gold_answers])}

Predicted answer:
{predicted_answer}

Evaluation criteria:
- Completely correct (1.0): The predicted answer contains all the key information of the standard answer and has no obvious errors
- Partially correct (0.5): The predicted answer contains some key information, but is incomplete or has some errors
- Incorrect (0.0): The predicted answer is irrelevant to the standard answer, or contains major errors, or is answered "Unanswerable" but is actually answerable

Please return only one score: 1.0, 0.5, or 0.0

Score:"""

    messages = [
        {"role": "system", "content": "You are a professional question-answer evaluation expert. Please strictly follow the requirements to return the score."},
        {"role": "user", "content": prompt}
    ]

    conv_record = {
        "input": {
            "model": model,
            "messages": messages,
        },
        "output": None,
        "score": None,
        "error": None,
    }

    try:
        if delay > 0:
            time.sleep(delay)
        response = client.chat.completions.create(model=model, messages=messages)

        score_text = response.choices[0].message.content.strip()
        conv_record["output"] = score_text

        # 提取分数
        if "1.0" in score_text or "1" == score_text:
            score = 1.0
        elif "0.5" in score_text:
            score = 0.5
        else:
            score = 0.0

        conv_record["score"] = score
        return score, conv_record

    except Exception as e:
        msg = str(e)
        conv_record["error"] = msg
        # Fatal, non-retryable conditions: do NOT continue writing zeros.
        # A quota/auth failure otherwise yields a fully-zero .acc.json that
        # looks exactly like a genuine score of 0.
        fatal = ("insufficient_quota", "exceeded your current quota",
                 "invalid_api_key", "Incorrect API key", "401")
        if any(f.lower() in msg.lower() for f in fatal):
            raise FatalJudgeError(
                "Aborting: fatal API error (billing/auth), not a model score.\n"
                f"  {msg}\n"
                "  Fix the account, then re-run. No partial scores were saved."
            )
        print(f"Error calling GPT API: {e}")
        return None, conv_record

def _eval_task(task, client, model, delay):
    """Worker function for a single evaluation task."""
    paper_id, idx, question, predicted, gold = task
    score, conv_record = evaluate_answer_with_gpt5(question, predicted, gold, client, model, delay)
    conv_record["paper_id"] = paper_id
    conv_record["question_idx"] = idx
    conv_record["question"] = question
    conv_record["predicted_answer"] = predicted
    conv_record["gold_answers"] = gold
    return paper_id, idx, score, conv_record

def process_paper_results(data, client, model="gpt-4o", delay=0.0, max_workers=8):
    """处理所有论文的评估结果"""

    # Flatten all questions into a task list
    tasks = []
    for paper_id, paper_data in data['paper_results'].items():
        for idx, result in enumerate(paper_data['results']):
            tasks.append((
                paper_id,
                idx,
                result['question'],
                result['predicted_answer'],
                result['gold_answers'],
            ))

    print(f"Submitting {len(tasks)} tasks to {max_workers} workers...")

    # Submit all tasks to thread pool
    futures = {}
    conv_logs = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for task in tasks:
            future = executor.submit(_eval_task, task, client, model, delay)
            futures[future] = task

        # Collect results with progress bar
        results_map = {}  # (paper_id, idx) -> score
        errors = 0
        for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating"):
            try:
                paper_id, idx, score, conv_record = future.result()
                results_map[(paper_id, idx)] = score
                conv_logs.append(conv_record)
            except Exception as e:
                task = futures[future]
                if isinstance(e, FatalJudgeError):
                    print(f"\nFATAL: {e}")
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise SystemExit(2)
                print(f"Worker exception for paper={task[0]} idx={task[1]}: {e}")
                results_map[(task[0], task[1])] = None
                conv_logs.append({
                    "paper_id": task[0], "question_idx": task[1],
                    "question": task[2], "error": str(e),
                })
                errors += 1

    if errors > 0:
        print(f"Warning: {errors} tasks failed with exceptions")

    # Write scores back and compute aggregates
    total_questions = 0
    total_score = 0
    paper_scores = {}

    for paper_id, paper_data in data['paper_results'].items():
        paper_total = 0
        paper_count = 0

        for idx, result in enumerate(paper_data['results']):
            score = results_map.get((paper_id, idx))
            if score is not None:
                result['gpt5_score'] = score
                paper_total += score
                paper_count += 1
                total_questions += 1
                total_score += score
            else:
                result['gpt5_score'] = None

        paper_avg = paper_total / paper_count if paper_count > 0 else 0
        paper_scores[paper_id] = {
            'avg_score': paper_avg,
            'total_questions': paper_count
        }
        paper_data['gpt5_avg_score'] = paper_avg

    # 计算总体统计
    overall_avg = total_score / total_questions if total_questions > 0 else 0

    data['gpt5_evaluation'] = {
        'total_questions_evaluated': total_questions,
        'overall_avg_score': overall_avg,
        'paper_scores': paper_scores
    }

    return data, conv_logs

def main():
    parser = argparse.ArgumentParser(description="使用GPT-5评估问答结果")
    parser.add_argument("--input_file", type=str, required=True,
                       help="输入JSON文件路径")
    parser.add_argument("--output_file", type=str, default=None,
                       help="输出JSON文件路径（可选，默认在输入文件名基础上添加.acc后缀）")
    parser.add_argument("--conv_log_file", type=str, default=None,
                       help="对话日志文件路径（可选，默认在输出文件名基础上生成 .conv.jsonl）")
    parser.add_argument("--api_key", type=str, default=os.environ.get('OPENAI_API_KEY', ''),
                       help="OpenAI API密钥")
    parser.add_argument("--model", type=str, default="gpt-5",
                       help="使用的模型 (默认: gpt-5)")
    parser.add_argument("--delay", type=float, default=0.0,
                       help="API调用间隔秒数 (默认: 0.0)")
    parser.add_argument("--max_workers", type=int, default=8,
                       help="并行线程数 (默认: 8)")

    args = parser.parse_args()

    if args.output_file is None:
        input_path = Path(args.input_file)
        output_path = input_path.parent / f"{input_path.stem}.acc{input_path.suffix}"
        args.output_file = str(output_path)

    if args.conv_log_file is None:
        out_path = Path(args.output_file)
        args.conv_log_file = str(out_path.parent / f"{out_path.stem}.conv.jsonl")

    # 初始化OpenAI客户端
    client = OpenAI(api_key=args.api_key)

    # 加载数据
    print(f"加载数据从: {args.input_file}")
    data = load_json(args.input_file)

    print(f"总共需要评估 {data['final_stats']['total_questions_evaluated']} 个问题")

    # 处理评估
    evaluated_data, conv_logs = process_paper_results(data, client, args.model, args.delay, args.max_workers)

    # 保存结果
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(evaluated_data, f, indent=2, ensure_ascii=False)

    # 保存对话日志（按 paper_id, question_idx 排序）
    conv_logs.sort(key=lambda x: (x.get("paper_id", ""), x.get("question_idx", 0)))
    with open(args.conv_log_file, 'w', encoding='utf-8') as f:
        for record in conv_logs:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"\n评估完成!")
    print(f"总体平均分: {evaluated_data['gpt5_evaluation']['overall_avg_score']:.4f}")
    print(f"结果已保存到: {args.output_file}")
    print(f"对话日志已保存到: {args.conv_log_file}")

if __name__ == "__main__":
    main()
