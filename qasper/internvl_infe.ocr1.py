# ocr1 (TWO-STAGE OCR: transcribe pages, then answer from text only) for InternVL3-8B.
# Generated from internvl_infe.ocr2.py -- only the inference function differs;
# stage prompts are copied verbatim from qwen_infe.ocr1.py.
# python internvl_infe.ocr1.py --qasper_json ./dummy_data/qasper_data/qasper_test.json \
#   --pdfs_dir ./dummy_data/pdfs/ --output_dir ./qasper_results_ocr1_internvl
import torch
from transformers import AutoTokenizer, AutoModel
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
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

# Set cache directories
os.environ.setdefault("TRANSFORMERS_CACHE", "./hf_cache")
os.environ.setdefault("HF_HOME", "./hf_cache")

# Constants for image preprocessing
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate QASPER dataset using InternVL3-8B with PDF input')
    
    parser.add_argument('--qasper_json', type=str, required=True,
                        help='Path to QASPER dataset JSON file')
    parser.add_argument('--pdfs_dir', type=str, required=True,
                        help='Directory containing PDF files')
    parser.add_argument('--output_dir', type=str, default="./qasper_results",
                        help='Directory to save evaluation results')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for processing')
    parser.add_argument('--start', type=int, default=0,
                        help='Start index for processing')
    parser.add_argument('--end', type=int, default=None,
                        help='End index for processing')
    # OCR batching (ocr1 only): pages transcribed per call
    parser.add_argument('--ocr_batch_size', type=int, default=1,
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
    
    # InternVL specific parameters
    parser.add_argument('--image_size', type=int, default=448,
                        help='Image size for InternVL preprocessing')
    parser.add_argument('--max_num', type=int, default=12,
                        help='Max number of image tiles for dynamic preprocessing')
    
    return parser.parse_args()

def build_transform(input_size):
    """Build image transformation pipeline"""
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    """Find the closest aspect ratio"""
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    """Dynamic preprocessing for images"""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # Calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # Find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # Calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # Resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        row = i // target_aspect_ratio[0]
        col = i % target_aspect_ratio[0]
        box = (
            col * image_size,
            row * image_size,
            (col + 1) * image_size,
            (row + 1) * image_size
        )
        # Split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def load_image_for_internvl(image_input, transform, input_size=448, max_num=12):
    """Load and preprocess image for InternVL"""
    try:
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, Image.Image):
            image = image_input.convert('RGB')
        else:
            raise ValueError(f"Unsupported image type: {type(image_input)}")

        images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(img) for img in images]
        pixel_values = torch.stack(pixel_values)
        return pixel_values

    except Exception as e:
        print(f"Error loading image: {e}")
        raise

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

def setup_gpu_environment(args):
    """设置GPU环境"""
    print("Setting up GPU environment...")
    
    # 检查CUDA可用性
    if not torch.cuda.is_available():
        print("Warning: CUDA is not available. Using CPU.")
        return None, "cpu", "cpu"
    
    # 显示可用GPU信息
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")
    for i in range(num_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
    
    # 配置设备映射
    device_map = None
    target_device = None
    
    if args.gpu_id is not None:
        # 指定单个GPU
        if args.gpu_id >= num_gpus:
            raise ValueError(f"GPU {args.gpu_id} not available. Only {num_gpus} GPUs found.")
        
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        device_map = {"": 0}
        target_device = f"cuda:{args.gpu_id}"
        print(f"Using single GPU: {args.gpu_id}")
        
    elif args.gpu_ids is not None:
        # 指定多个GPU
        gpu_ids = [int(x) for x in args.gpu_ids]
        for gpu_id in gpu_ids:
            if gpu_id >= num_gpus:
                raise ValueError(f"GPU {gpu_id} not available. Only {num_gpus} GPUs found.")
        
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        device_map = args.device_map
        target_device = f"cuda:{gpu_ids[0]}"
        print(f"Using multiple GPUs: {gpu_ids}")
        
    else:
        # 自动检测
        device_map = args.device_map
        target_device = "cuda"
        print(f"Using automatic GPU detection with device_map: {device_map}")
    
    # 配置最大内存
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

def load_model_and_tokenizer(args):
    """加载InternVL3-8B模型和tokenizer"""
    print("Loading InternVL3-8B model and tokenizer...")
    model_path = "OpenGVLab/InternVL3-8B"
    dir_path = os.environ.get("HF_HOME", "./hf_cache")
    
    # 设置GPU环境
    max_memory, device_map, target_device = setup_gpu_environment(args)
    
    # 构建模型加载参数
    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
        "cache_dir": dir_path,
    }
    
    if device_map:
        model_kwargs["device_map"] = device_map
    
    if max_memory:
        model_kwargs["max_memory"] = max_memory
    
    if args.cpu_offload:
        model_kwargs["offload_folder"] = os.path.join(dir_path, "offload")
        os.makedirs(model_kwargs["offload_folder"], exist_ok=True)
    
    if args.low_memory:
        model_kwargs["low_cpu_mem_usage"] = True
    
    print(f"Model loading configuration:")
    for key, value in model_kwargs.items():
        print(f"  {key}: {value}")
    
    # 加载模型
    try:
        model = AutoModel.from_pretrained(
            model_path,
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
            "trust_remote_code": True,
            "cache_dir": dir_path,
            "device_map": "auto"
        }
        
        model = AutoModel.from_pretrained(
            model_path,
            **simple_kwargs
        )
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        cache_dir=dir_path,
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
    
    # 显示GPU内存使用情况
    if torch.cuda.is_available():
        print(f"\nGPU Memory Usage:")
        for i in range(torch.cuda.device_count()):
            if f"cuda:{i}" in str(model.device) or device_map == "auto":
                allocated = torch.cuda.memory_allocated(i) / 1024**3
                reserved = torch.cuda.memory_reserved(i) / 1024**3
                total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"  GPU {i}: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved, {total:.1f}GB total")
    
    return model, tokenizer, target_device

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

def extract_text_from_images_internvl(pdf_images, model, tokenizer, target_device, args, batch_size=1):
    """Stage 1: OCR the PDF pages with the VLM itself.

    Prompt copied verbatim from qwen_infe.ocr1.py so the ocr1 setting is
    identical across models. Pages are processed in batches to bound memory.
    """
    transform = build_transform(input_size=args.image_size)
    all_text = []

    for start_idx in range(0, len(pdf_images), batch_size):
        end_idx = min(start_idx + batch_size, len(pdf_images))
        batch_images = pdf_images[start_idx:end_idx]

        try:
            pixel_values_list = []
            for img in batch_images:
                pv = load_image_for_internvl(
                    img, transform, input_size=args.image_size, max_num=args.max_num
                )
                pixel_values_list.append(pv)
            all_pixel_values = torch.cat(pixel_values_list, dim=0)
            all_pixel_values = all_pixel_values.to(torch.bfloat16).to(target_device)

            image_tags = "<image>\n" * len(batch_images)
            ocr_prompt = (
                image_tags
                + "You are an OCR assistant. Please extract ALL text content from the "
                  "given images. Output the text exactly as it appears, maintaining the "
                  "original structure and formatting as much as possible. Include "
                  "questions, options, formulas, and any other text you can see.\n\n"
                + f"Please extract all text content from these images (pages {start_idx+1} to {end_idx})."
            )

            generation_config = dict(
                max_new_tokens=4096,  # OCR needs more tokens (matches qwen_infe.ocr1.py)
                do_sample=False,
                temperature=0.0,
                num_beams=1
            )

            with torch.no_grad():
                response = model.chat(
                    tokenizer,
                    all_pixel_values,
                    ocr_prompt,
                    generation_config
                )

            if response:
                all_text.append(response.strip())

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"  Error during OCR on pages {start_idx+1}-{end_idx}: {e}")
            continue

    if not all_text:
        return None
    return "\n\n".join(all_text)


def answer_question_with_text_internvl(question, extracted_text, model, tokenizer, target_device):
    """Stage 2: answer from the transcription only — no image is passed.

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
        generation_config = dict(
            max_new_tokens=512,
            do_sample=False,
            temperature=0.0,
            num_beams=1
        )
        with torch.no_grad():
            # pixel_values=None -> text-only chat, which is what makes this
            # the two-stage setting: the model never sees the pages again.
            response = model.chat(
                tokenizer,
                None,
                prompt,
                generation_config
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return response.strip()

    except Exception as e:
        import traceback
        print(f"  Error answering question: {e}")
        traceback.print_exc()
        return None


def generate_answer_with_pdf(question, pdf_images, model, tokenizer, target_device, args):
    """Two-step (ocr1): OCR the pages, then answer from the text alone.

    Keeps the ocr2 signature so the evaluation loop is untouched.
    """
    ocr_bs = getattr(args, "ocr_batch_size", 1)

    _k = _ocr_cache_key(pdf_images)
    if _OCR_CACHE["key"] == _k:
        extracted_text = _OCR_CACHE["text"]
    else:
        extracted_text = extract_text_from_images_internvl(
        pdf_images, model, tokenizer, target_device, args, batch_size=ocr_bs
        )
        _OCR_CACHE["key"], _OCR_CACHE["text"] = _k, extracted_text
    if extracted_text is None:
        print("  Failed to extract text from images")
        return None
    print(f"  Extracted {len(extracted_text)} characters")

    answer = answer_question_with_text_internvl(
        question, extracted_text, model, tokenizer, target_device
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

def evaluate_paper(paper_id, paper_data, pdfs_dir, model, tokenizer, target_device, args):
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
        
        # 生成答案
        pred_answer = generate_answer_with_pdf(question, pdf_images, model, tokenizer, target_device, args)
        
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


def evaluate_qasper_dataset(data, pdfs_dir, model, tokenizer, target_device, args):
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
        result = evaluate_paper(paper_id, paper_data, pdfs_dir, model, tokenizer, target_device, args)
        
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
    detailed_file = os.path.join(output_dir, 'internvl3_detailed_results.json')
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
    
    summary_file = os.path.join(output_dir, 'internvl3_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    # 生成文本报告
    report_file = os.path.join(output_dir, 'internvl3_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("QASPER Evaluation with InternVL3-8B\n")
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
    model, tokenizer, target_device = load_model_and_tokenizer(args)
    
    # 运行评估
    print("\nStarting QASPER evaluation with InternVL3-8B...")
    results = evaluate_qasper_dataset(data, args.pdfs_dir, model, tokenizer, target_device, args)
    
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