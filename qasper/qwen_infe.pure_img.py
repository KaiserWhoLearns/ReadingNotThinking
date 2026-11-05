# python qwen_infe.pure_img.py --qasper_json ./dummy_data/qasper_data/qasper_test.json --pdfs_dir ./dummy_data/pdfs/ --output_dir ./qasper_results_pure_img_qwen_7b --batch_size 4 --model_path Qwen/Qwen2.5-VL-7B-Instruct --visualization_dir ./visualization_qwen
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import os
import json
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont
import argparse
import re
import string
import fitz  # PyMuPDF
from pathlib import Path
import numpy as np
from collections import defaultdict, Counter
import textwrap

# Set cache directories
os.environ.setdefault("TRANSFORMERS_CACHE", "./hf_cache")
os.environ.setdefault("HF_HOME", "./hf_cache")

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate QASPER dataset using Qwen2.5-VL with PDF input')
    
    parser.add_argument('--qasper_json', type=str, required=True,
                        help='Path to QASPER dataset JSON file')
    parser.add_argument('--pdfs_dir', type=str, required=True,
                        help='Directory containing PDF files')
    parser.add_argument('--output_dir', type=str, default="./qasper_results_pure_img_qwen",
                        help='Directory to save evaluation results')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for processing')
    parser.add_argument('--start', type=int, default=0,
                        help='Start index for processing')
    parser.add_argument('--end', type=int, default=None,
                        help='End index for processing')
    parser.add_argument('--max_pages', type=int, default=8,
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
    
    # 模型配置
    parser.add_argument('--model_path', type=str, default='Qwen/Qwen2.5-VL-7B-Instruct',
                        help='Path or name of the Qwen model to use')
    parser.add_argument('--cache_dir', type=str, 
                        default=os.environ.get('HF_HOME', './hf_cache'),
                        help='Directory to cache the model')
    
    # GPU配置选项
    parser.add_argument('--gpu_ids', type=str, nargs='*', default=None,
                        help='Specific GPU IDs to use (e.g., --gpu_ids 0 1 2)')
    parser.add_argument('--gpu_id', type=int, default=None,
                        help='Single GPU ID to use (e.g., --gpu_id 0)')
    parser.add_argument('--device_map', type=str, default="auto",
                        choices=['auto', 'balanced', 'balanced_low_0', 'sequential'],
                        help='Device mapping strategy for multi-GPU')
    parser.add_argument('--max_memory', type=str, default=None,
                        help='Max memory per GPU (e.g., "20GB" or "0:20GB,1:20GB")')
    parser.add_argument('--cpu_offload', action='store_true',
                        help='Enable CPU offloading for large models')
    parser.add_argument('--low_memory', action='store_true',
                        help='Enable low memory mode')
    
    # 新增参数
    parser.add_argument('--font_path', type=str, default='./font/NotoSansMath.otf',
                        help='Path to font file for question rendering')
    parser.add_argument('--visualize_samples', type=int, default=3,
                        help='Number of samples to visualize for verification')
    parser.add_argument('--visualization_dir', type=str, default='./visualization',
                        help='Directory to save visualization samples')
    
    return parser.parse_args()

def create_question_image(question_text, width, font_path, font_size=32, padding=40):
    """
    创建问题文本的图片
    
    Args:
        question_text: 问题文本
        width: 图片宽度（与PDF页面宽度一致）
        font_path: 字体文件路径
        font_size: 字体大小
        padding: 边距
    
    Returns:
        PIL Image对象
    """
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception as e:
        # HARD FAIL. The old behaviour fell back to ImageFont.load_default(),
        # a tiny bitmap face that renders the question ~4x smaller and leaves
        # it unreadable, while the run still reports success. A missing font
        # must stop the run, not silently invalidate it.
        raise RuntimeError(
            f"Font could not be loaded from {font_path!r}: {e}. "
            "Refusing to fall back to the default bitmap font, which would "
            "render the question illegibly and produce invalid results."
        )
    
    # 文本换行处理
    max_width = width - 2 * padding
    
    # 使用textwrap进行文本换行
    wrapper = textwrap.TextWrapper(width=int(max_width / (font_size * 0.6)))
    wrapped_lines = []
    for line in question_text.split('\n'):
        wrapped_lines.extend(wrapper.wrap(line) if line else [''])
    
    # 计算所需高度
    line_height = font_size + 10
    text_height = len(wrapped_lines) * line_height
    total_height = text_height + 2 * padding + 20  # 额外空间
    
    # 创建白底图片
    img = Image.new('RGB', (width, total_height), color='white')
    draw = ImageDraw.Draw(img)
    
    # 绘制问题标题
    title = "Question:"
    draw.text((padding, padding), title, fill='black', font=font)
    
    # 绘制问题文本
    y_offset = padding + line_height + 10
    for line in wrapped_lines:
        draw.text((padding, y_offset), line, fill='black', font=font)
        y_offset += line_height
    
    return img

def concatenate_question_and_pdf(question_img, pdf_first_page):
    """
    将问题图片与PDF第一页垂直拼接
    
    Args:
        question_img: 问题图片
        pdf_first_page: PDF第一页图片
    
    Returns:
        拼接后的PIL Image对象
    """
    # 确保宽度一致
    if question_img.width != pdf_first_page.width:
        # 调整问题图片宽度以匹配PDF页面
        new_height = int(question_img.height * pdf_first_page.width / question_img.width)
        question_img = question_img.resize((pdf_first_page.width, new_height), Image.LANCZOS)
    
    # 创建新图片（垂直拼接）
    total_height = question_img.height + pdf_first_page.height
    combined_img = Image.new('RGB', (pdf_first_page.width, total_height), color='white')
    
    # 粘贴问题图片（顶部）
    combined_img.paste(question_img, (0, 0))
    
    # 粘贴PDF第一页（底部）
    combined_img.paste(pdf_first_page, (0, question_img.height))
    
    return combined_img

def extract_gold_answers(qa):
    """从QASPER格式中提取参考答案"""
    
    if isinstance(qa, str):
        return []
    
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

def setup_gpu_environment(args):
    """设置GPU环境"""
    print("Setting up GPU environment...")
    
    if not torch.cuda.is_available():
        print("Warning: CUDA is not available. Using CPU.")
        return None, "cpu", "cpu"
    
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")
    for i in range(num_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
    
    device_map = None
    target_device = None
    
    if args.gpu_id is not None:
        if args.gpu_id >= num_gpus:
            raise ValueError(f"GPU {args.gpu_id} not available. Only {num_gpus} GPUs found.")
        
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        device_map = {"": 0}
        target_device = f"cuda:{args.gpu_id}"
        print(f"Using single GPU: {args.gpu_id}")
        
    elif args.gpu_ids is not None:
        gpu_ids = [int(x) for x in args.gpu_ids]
        for gpu_id in gpu_ids:
            if gpu_id >= num_gpus:
                raise ValueError(f"GPU {gpu_id} not available. Only {num_gpus} GPUs found.")
        
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        device_map = args.device_map
        target_device = f"cuda:{gpu_ids[0]}"
        print(f"Using multiple GPUs: {gpu_ids}")
        
    else:
        device_map = args.device_map
        target_device = "cuda"
        print(f"Using automatic GPU detection with device_map: {device_map}")
    
    max_memory = None
    if args.max_memory:
        if ":" in args.max_memory:
            max_memory = {}
            for item in args.max_memory.split(","):
                gpu_id, memory = item.split(":")
                max_memory[int(gpu_id)] = memory
        else:
            if args.gpu_ids:
                max_memory = {int(gpu_id): args.max_memory for gpu_id in args.gpu_ids}
            else:
                max_memory = {i: args.max_memory for i in range(num_gpus)}
        
        print(f"Max memory per GPU: {max_memory}")
    
    return max_memory, device_map, target_device

def load_model_and_processor(args):
    """加载模型和处理器"""
    print(f"Loading Qwen model from: {args.model_path}")
    
    max_memory, device_map, target_device = setup_gpu_environment(args)
    
    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "flash_attention_2",
        "cache_dir": args.cache_dir,
    }
    
    if device_map:
        model_kwargs["device_map"] = device_map
    
    if max_memory:
        model_kwargs["max_memory"] = max_memory
    
    if args.cpu_offload:
        model_kwargs["offload_folder"] = os.path.join(args.cache_dir, "offload")
        os.makedirs(model_kwargs["offload_folder"], exist_ok=True)
    
    if args.low_memory:
        model_kwargs["low_cpu_mem_usage"] = True
    
    print(f"Model loading configuration:")
    for key, value in model_kwargs.items():
        print(f"  {key}: {value}")
    
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_path,
            **model_kwargs
        )
        print(f"Model loaded successfully on device: {target_device}")
        
        if hasattr(model, 'hf_device_map'):
            print("Model device mapping:")
            for name, device in model.hf_device_map.items():
                print(f"  {name}: {device}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying with simpler configuration...")
        
        simple_kwargs = {
            "torch_dtype": torch.bfloat16,
            "cache_dir": args.cache_dir,
            "device_map": "auto"
        }
        
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_path,
            **simple_kwargs
        )
    
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        cache_dir=args.cache_dir,
    )
    
    if torch.cuda.is_available():
        print(f"\nGPU Memory Usage:")
        for i in range(torch.cuda.device_count()):
            if f"cuda:{i}" in str(model.device) or device_map == "auto":
                allocated = torch.cuda.memory_allocated(i) / 1024**3
                reserved = torch.cuda.memory_reserved(i) / 1024**3
                total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"  GPU {i}: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved, {total:.1f}GB total")
    
    return model, processor, target_device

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
    
    answers = question_data.get('answers', {})
    
    if isinstance(answers, dict):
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
    
    total_questions = 0
    question_types = defaultdict(int)
    papers_with_qas = 0
    
    for paper_id, paper_data in data.items():
        if not isinstance(paper_data, dict):
            print(f"Warning: Invalid data structure for paper {paper_id}")
            continue
        
        qas_dict = paper_data.get('qas', {})
        
        if not isinstance(qas_dict, dict):
            print(f"Warning: 'qas' is not a dict for paper {paper_id}")
            continue
        
        questions = qas_dict.get('question', [])
        answers_list = qas_dict.get('answers', [])
        
        if questions:
            papers_with_qas += 1
            paper_questions = len(questions)
            total_questions += paper_questions
            
            for i, question in enumerate(questions):
                qa = {
                    'question': question,
                    'answers': answers_list[i] if i < len(answers_list) else []
                }
                q_type = classify_question_type(qa)
                question_types[q_type] += 1
    
    print(f"\nDataset statistics:")
    print(f"  Papers with QAs: {papers_with_qas}")
    print(f"  Total questions: {total_questions}")
    print(f"  Average questions per paper: {total_questions/papers_with_qas if papers_with_qas > 0 else 0:.2f}")
    
    print(f"\nQuestion types distribution:")
    for q_type, count in sorted(question_types.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total_questions * 100) if total_questions > 0 else 0
        print(f"  {q_type}: {count} ({percentage:.1f}%)")
    
    return data

def generate_answer_with_qwen(pdf_images, model, processor, target_device):
    """使用Qwen模型生成答案 - 问题已嵌入第一张图片，无需额外文本"""
    
    # 系统提示：说明问题显示在第一张图片顶部
    system_prompt = """You are an AI assistant that reads academic papers and answers questions about them. 
The question is displayed at the top of the first image, followed by the paper pages.
Please read the provided paper pages carefully and answer the question based on the content you can see.
If you cannot find the answer in the provided pages, please say "I cannot find the answer in the provided pages."
Provide clear, concise answers based only on what you can observe in the paper."""
    
    # 用户提示：简单说明
    user_prompt = "Please answer the question shown at the top of the first image based on the paper content shown in the subsequent pages."
    
    # 构建消息
    user_content = []
    
    # 添加所有图片（第一张已包含问题）
    for img in pdf_images:
        user_content.append({
            "type": "image", 
            "image": img
        })
    
    # 添加提示文本
    user_content.append({
        "type": "text",
        "text": user_prompt
    })
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]
    
    try:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, images=pdf_images, return_tensors="pt")
        
        if target_device and target_device != "cpu":
            inputs = inputs.to(target_device)
        
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, 
                max_new_tokens=512, 
                temperature=0.1,
                do_sample=True,
                pad_token_id=processor.tokenizer.eos_token_id
            )
            generated_ids = output_ids[0][inputs.input_ids.shape[1]:]
            response = processor.decode(generated_ids, skip_special_tokens=True)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return response.strip()
    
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

def visualize_sample(combined_img, question, paper_id, question_idx, save_dir):
    """保存可视化样本用于验证"""
    os.makedirs(save_dir, exist_ok=True)
    
    filename = f"{paper_id}_q{question_idx}_combined.png"
    filepath = os.path.join(save_dir, filename)
    
    combined_img.save(filepath)
    
    # 保存问题文本到txt文件
    txt_filename = f"{paper_id}_q{question_idx}_question.txt"
    txt_filepath = os.path.join(save_dir, txt_filename)
    with open(txt_filepath, 'w', encoding='utf-8') as f:
        f.write(f"Paper ID: {paper_id}\n")
        f.write(f"Question Index: {question_idx}\n")
        f.write(f"Question: {question}\n")
    
    print(f"Saved visualization: {filepath}")
    return filepath

def evaluate_paper(paper_id, paper_data, pdfs_dir, model, processor, target_device, args):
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
    
    for i, qa in enumerate(tqdm(qas, desc=f"Questions for {paper_id}", leave=False)):
        question = qa.get('question', '')
        gold_answers = extract_gold_answers(qa)
        question_type = classify_question_type(qa)
        
        # 创建问题图片
        question_img = create_question_image(
            question, 
            pdf_images[0].width, 
            args.font_path,
            font_size=38,
            padding=40
        )
        
        # 与PDF第一页拼接
        combined_first_page = concatenate_question_and_pdf(question_img, pdf_images[0])
        
        # 替换pdf_images的第一页
        modified_pdf_images = [combined_first_page] + pdf_images[1:]
        
        # 可视化前几个样本
        if i < args.visualize_samples:
            visualize_sample(combined_first_page, question, paper_id, i, args.visualization_dir)
        
        # 生成答案 - 使用Qwen模型
        pred_answer = generate_answer_with_qwen(modified_pdf_images, model, processor, target_device)
        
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


def evaluate_qasper_dataset(data, pdfs_dir, model, processor, target_device, args):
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
        result = evaluate_paper(paper_id, paper_data, pdfs_dir, model, processor, target_device, args)
        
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

def save_results(results, output_dir):
    """保存评估结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存详细结果
    detailed_file = os.path.join(output_dir, 'qasper_detailed_results.json')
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
    
    summary_file = os.path.join(output_dir, 'qasper_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    # 生成文本报告
    report_file = os.path.join(output_dir, 'qasper_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("QASPER Multimodal Evaluation Results (Pure Image with Qwen)\n")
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
    
    # 检查字体文件
    if not os.path.exists(args.font_path):
        raise SystemExit(
            f"Font file '{args.font_path}' not found. Pass --font_path to a real "
            "font; refusing to run with the default bitmap font.")
    
    # 创建可视化目录
    os.makedirs(args.visualization_dir, exist_ok=True)
    print(f"Visualization samples will be saved to: {args.visualization_dir}")
    
    # 加载数据
    data = load_qasper_data(args.qasper_json)
    
    # 加载模型
    model, processor, target_device = load_model_and_processor(args)
    
    # 运行评估
    print("\nStarting QASPER evaluation with question images embedded in first page (Qwen)...")
    print(f"First {args.visualize_samples} samples from each paper will be visualized for verification.")
    results = evaluate_qasper_dataset(data, args.pdfs_dir, model, processor, target_device, args)
    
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
    print(f"  Visualizations: {args.visualization_dir}")

if __name__ == "__main__":
    main()