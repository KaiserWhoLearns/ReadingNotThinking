"""
QASPER文本转PDF - 将论文paragraphs均匀分成8页并生成PDF
python render_qasper_pdfs.py --qasper_json dummy_data/qasper_data/qasper_test.json --output_dir dummy_data/rendered_pdfs --font_path font/NotoSansMath.otf
"""

import os
import json
from tqdm import tqdm
import argparse
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
import io
import textwrap

def parse_args():
    parser = argparse.ArgumentParser(description='Convert QASPER papers to PDF with 8 pages each')
    
    parser.add_argument('--qasper_json', type=str, required=True,
                        help='Path to QASPER dataset JSON file')
    parser.add_argument('--output_dir', type=str, default="dummy_data/rendered_pdfs",
                        help='Directory to save PDF files')
    parser.add_argument('--font_path', type=str,
                        default='/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf',
                        help='Path to font file')
    parser.add_argument('--font_size', type=int, default=None,
                        help='Font size for text rendering (None for auto-adaptive)')
    parser.add_argument('--line_spacing', type=float, default=1.8,
                        help='Line spacing multiplier')
    parser.add_argument('--margin', type=int, default=60,
                        help='Page margin in pixels')
    parser.add_argument('--start', type=int, default=0,
                        help='Start index for processing')
    parser.add_argument('--end', type=int, default=None,
                        help='End index for processing')
    parser.add_argument('--paper_ids', type=str, nargs='*',
                        help='Specific paper IDs to process')
    
    return parser.parse_args()

def load_qasper_data(json_file):
    """加载QASPER数据集"""
    print(f"Loading QASPER data from {json_file}...")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} papers")
    return data

def extract_paper_text_with_sections(full_text):
    """从full_text的paragraphs中提取论文文本，保留section信息"""
    if not isinstance(full_text, dict):
        return []
    
    paragraphs = full_text.get('paragraphs', [])
    section_names = full_text.get('section_name', [])
    
    # 将所有文本组合成一个列表，包含section标题和段落
    all_text_parts = []
    
    for section_name, section_paragraphs in zip(section_names, paragraphs):
        if section_name and section_name.strip():
            # 添加section标题
            all_text_parts.append(('section', section_name.strip()))
        
        for para in section_paragraphs:
            if para and para.strip():
                # 添加段落
                all_text_parts.append(('paragraph', para.strip()))
    
    return all_text_parts

def split_text_by_tokens(text_parts, num_pages=8):
    """按照token数量将文本均匀分成指定数量的页面"""
    if not text_parts:
        return [[] for _ in range(num_pages)]
    
    # 计算每个部分的token数量（简单估算：空格分词）
    token_counts = []
    for text_type, text in text_parts:
        # section标题权重稍高（因为占用更多视觉空间）
        if text_type == 'section':
            token_count = len(text.split()) * 1.5
        else:
            token_count = len(text.split())
        token_counts.append(token_count)
    
    # 计算总token数和每页应有的token数
    total_tokens = sum(token_counts)
    tokens_per_page = total_tokens / num_pages
    
    # 分配内容到各页
    pages = []
    current_page = []
    current_page_tokens = 0
    
    for i, (text_part, token_count) in enumerate(zip(text_parts, token_counts)):
        # 检查是否应该开始新页面
        if current_page_tokens > 0 and current_page_tokens + token_count > tokens_per_page * 1.2:
            # 如果当前页面已有内容，且加入新内容会超过目标的120%，则开始新页
            if len(pages) < num_pages - 1:  # 确保不超过总页数
                pages.append(current_page)
                current_page = [text_part]
                current_page_tokens = token_count
            else:
                # 最后一页，必须加入
                current_page.append(text_part)
                current_page_tokens += token_count
        else:
            # 添加到当前页
            current_page.append(text_part)
            current_page_tokens += token_count
            
            # 检查是否达到页面token目标
            if current_page_tokens >= tokens_per_page and len(pages) < num_pages - 1:
                pages.append(current_page)
                current_page = []
                current_page_tokens = 0
    
    # 添加最后一页
    if current_page:
        pages.append(current_page)
    
    # 确保正好有num_pages页
    while len(pages) < num_pages:
        pages.append([])
    
    # 如果超过num_pages，合并最后几页
    while len(pages) > num_pages:
        last_page = pages.pop()
        pages[-1].extend(last_page)
    
    return pages

def calculate_optimal_font_size_for_pdf(all_pages, font_path, margin=60):
    """基于整个PDF的内容计算最优字体大小（基于第一页）"""
    # A4尺寸
    dpi = 150
    a4_width = int(210 * dpi / 25.4)
    a4_height = int(297 * dpi / 25.4)
    
    # 使用第一页的内容来决定字体大小
    first_page = all_pages[0] if all_pages else []
    
    if not first_page:
        return 20  # 默认字体大小
    
    # 估算第一页的文本量
    total_chars = 0
    estimated_lines = 0
    
    for text_type, text in first_page:
        if text_type == 'section':
            total_chars += len(text) + 3
            estimated_lines += 2
        else:
            total_chars += len(text)
            estimated_lines += max(1, len(text) // 100)  # 假设每行100个字符
    
    # 如果内容很少，使用较大的字体
    if estimated_lines < 10:
        return 24
    
    # 可用高度
    available_height = a4_height - 2 * margin
    
    # 基于第一页计算理想的行高
    ideal_line_height = available_height / estimated_lines
    
    # 字体大小约为行高的60%
    optimal_font_size = int(ideal_line_height * 0.6)
    
    # 限制字体大小范围
    optimal_font_size = max(10, min(optimal_font_size, 28))
    
    return optimal_font_size

def render_text_to_image(text_parts, font_path, font_size=None, line_spacing=1.5, margin=50):
    """将文本渲染为A4大小的图像，自适应字体大小"""
    # A4尺寸 (210mm x 297mm) 转换为像素
    # 使用150 DPI 获得合理的文件大小
    dpi = 150
    a4_width = int(210 * dpi / 25.4)  # mm to pixels
    a4_height = int(297 * dpi / 25.4)
    
    # 如果没有指定字体大小，自动计算
    if font_size is None:
        font_size = calculate_optimal_font_size(text_parts, font_path, margin)
    
    # 创建白色背景图像
    img = Image.new('RGB', (a4_width, a4_height), color='white')
    draw = ImageDraw.Draw(img)
    
    # 加载字体
    # try:
    # 标题字体比正文大40%
    title_font = ImageFont.truetype(font_path, int(font_size * 1.4))
    text_font = ImageFont.truetype(font_path, font_size)
    # except:
    #     print(f"Warning: Could not load font from {font_path}, using default font")
    #     # 使用默认字体，但调整大小
    #     from PIL import ImageFont
    #     title_font = ImageFont.load_default()
    #     text_font = ImageFont.load_default()
    
    # 绘制文本
    x = margin
    y = margin
    line_height = int(font_size * line_spacing)
    max_width = a4_width - 2 * margin
    
    for text_type, text in text_parts:
        if text_type == 'section':
            # 绘制section标题
            # 添加额外的上下间距
            y += line_height * 0.3
            
            title_text = f"## {text}"
            
            # 使用更精确的文本换行
            lines = wrap_text_accurately(draw, title_text, title_font, max_width)
            
            for line in lines:
                if y + line_height * 1.4 > a4_height - margin:
                    break  # 页面已满
                
                # 绘制标题（稍微加粗）
                draw.text((x, y), line, fill='black', font=title_font)
                draw.text((x+1, y), line, fill='black', font=title_font)  # 轻微加粗效果
                y += int(line_height * 1.4)
            
            y += line_height * 0.5  # 标题后额外间距
            
        elif text_type == 'paragraph':
            # 绘制段落文本
            lines = wrap_text_accurately(draw, text, text_font, max_width)
            
            for line in lines:
                if y + line_height > a4_height - margin:
                    break  # 页面已满
                draw.text((x, y), line, fill='black', font=text_font)
                y += line_height
            
            # 段落间间距
            y += line_height * 0.5
        
        # 检查是否超出页面
        if y > a4_height - margin:
            break
    
    return img

def wrap_text_accurately(draw, text, font, max_width):
    """精确地换行文本以适应最大宽度"""
    lines = []
    words = text.split()
    
    if not words:
        return lines
    
    current_line = words[0]
    
    for word in words[1:]:
        test_line = current_line + " " + word
        
        # 使用textbbox获取精确的文本宽度
        bbox = draw.textbbox((0, 0), test_line, font=font)
        text_width = bbox[2] - bbox[0]
        
        if text_width <= max_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word
    
    # 添加最后一行
    if current_line:
        lines.append(current_line)
    
    return lines

def create_pdf_from_images(images, output_path):
    """将多张图像合并为PDF"""
    if not images:
        return
    
    # 获取第一张图像的尺寸作为PDF页面尺寸
    first_img = images[0]
    pdf_width, pdf_height = first_img.size
    
    # 转换为PDF点数 (1 point = 1/72 inch)
    # 使用150 DPI
    dpi = 150
    pdf_width_pt = pdf_width * 72 / dpi
    pdf_height_pt = pdf_height * 72 / dpi
    
    # 创建PDF
    c = canvas.Canvas(output_path, pagesize=(pdf_width_pt, pdf_height_pt))
    
    for img in images:
        # 将PIL图像转换为可用于reportlab的格式
        img_buffer = io.BytesIO()
        img.save(img_buffer, format='PNG')
        img_buffer.seek(0)
        
        # 在PDF中绘制图像
        c.drawImage(ImageReader(img_buffer), 0, 0, 
                   width=pdf_width_pt, height=pdf_height_pt)
        c.showPage()
    
    c.save()

def process_paper(paper_id, paper_data, args):
    """处理单篇论文，生成PDF"""
    
    # 提取论文文本
    full_text = paper_data.get('full_text', {})
    text_parts = extract_paper_text_with_sections(full_text)
    
    if not text_parts:
        print(f"Warning: No text found for paper {paper_id}")
        return False
    
    # 按token数量将文本分成8页
    pages_content = split_text_by_tokens(text_parts, num_pages=8)
    
    # 基于第一页计算整个PDF的固定字体大小
    fixed_font_size = calculate_optimal_font_size_for_pdf(pages_content, args.font_path, args.margin)
    
    # 如果用户指定了字体大小，使用用户指定的
    if args.font_size is not None:
        fixed_font_size = args.font_size
    
    print(f"Paper {paper_id}: Using fixed font size {fixed_font_size} for all pages")
    
    # 渲染每一页为图像（使用固定字体大小）
    images = []
    for page_num, page_content in enumerate(pages_content, 1):
        if not page_content:
            # 如果页面没有内容，创建空白页
            dpi = 150
            a4_width = int(210 * dpi / 25.4)
            a4_height = int(297 * dpi / 25.4)
            img = Image.new('RGB', (a4_width, a4_height), color='white')
        else:
            img = render_text_to_image(
                page_content,
                args.font_path,
                fixed_font_size,  # 使用固定字体大小
                args.line_spacing,
                args.margin
            )
        images.append(img)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 生成PDF文件
    output_path = os.path.join(args.output_dir, f"{paper_id}.pdf")
    create_pdf_from_images(images, output_path)
    
    token_stats = sum(len(text.split()) for _, text in text_parts)
    print(f"Generated PDF for {paper_id}: {output_path} (total tokens: ~{token_stats}, font size: {fixed_font_size})")
    return True

def main():
    args = parse_args()
    
    # 检查字体文件
    if not os.path.exists(args.font_path):
        print(f"Warning: Font file '{args.font_path}' not found, will use default font")
    
    # 检查QASPER文件
    if not os.path.exists(args.qasper_json):
        print(f"Error: QASPER JSON file '{args.qasper_json}' does not exist!")
        return
    
    # 加载数据
    data = load_qasper_data(args.qasper_json)
    
    # 选择要处理的论文
    papers_to_process = list(data.keys())[args.start:args.end]
    
    if args.paper_ids:
        papers_to_process = [pid for pid in papers_to_process if pid in args.paper_ids]
    
    print(f"\nProcessing {len(papers_to_process)} papers...")
    
    # 处理每篇论文
    success_count = 0
    failed_papers = []
    
    for paper_id in tqdm(papers_to_process, desc="Converting to PDF"):
        if paper_id not in data:
            continue
        
        paper_data = data[paper_id]
        success = process_paper(paper_id, paper_data, args)
        
        if success:
            success_count += 1
        else:
            failed_papers.append(paper_id)
    
    # 显示结果
    print(f"\n{'='*50}")
    print(f"Processing completed!")
    print(f"Successfully converted: {success_count}/{len(papers_to_process)} papers")
    
    if failed_papers:
        print(f"Failed papers: {', '.join(failed_papers)}")
    
    print(f"PDFs saved in: {args.output_dir}")

if __name__ == "__main__":
    main()