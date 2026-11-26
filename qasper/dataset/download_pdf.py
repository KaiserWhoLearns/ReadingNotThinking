import json
import os
import requests
import time
import re
from pathlib import Path

def is_arxiv_id(text):
    """检查是否是ArXiv ID格式"""
    if not isinstance(text, str):
        return False
    
    # ArXiv ID格式: YYMM.NNNN 或 arch-ive/YYMMnnn
    patterns = [
        r'^\d{4}\.\d{4,5}(v\d+)?$',  # 新格式: 1912.01214
        r'^[a-z-]+/\d{7}$',          # 旧格式: math-ph/0501001
    ]
    
    for pattern in patterns:
        if re.match(pattern, text):
            return True
    return False

def download_qasper_pdfs_quick(json_file_path, output_dir="qasper_pdfs", delay=1):
    """
    快速下载QASPER数据集PDF - 简化版本
    
    Args:
        json_file_path (str): QASPER数据集JSON文件路径
        output_dir (str): PDF保存目录
        delay (float): 请求间隔时间
    """
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # 设置请求头
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    # 加载数据
    print("加载数据集...")
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"找到 {len(data)} 篇文章")
    
    success_count = 0
    failed_count = 0
    
    for i, (paper_id, article_info) in enumerate(data.items()):
        print(f"\n处理 {i+1}/{len(data)}: {paper_id}")
        
        # 生成PDF URL
        pdf_url = None
        
        # 方法1: 检查paper_id是否是ArXiv格式
        if is_arxiv_id(paper_id):
            pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"
            print(f"  识别为ArXiv ID: {pdf_url}")
        
        # 方法2: 从文章信息中查找URL
        if not pdf_url and isinstance(article_info, dict):
            url_fields = ['url', 'pdf_url', 'paper_url', 'link', 'full_text', 'pdf_parse']
            for field in url_fields:
                if field in article_info and article_info[field]:
                    value = str(article_info[field])
                    if value.endswith('.pdf') or 'arxiv.org/pdf' in value:
                        pdf_url = value
                        print(f"  从字段 '{field}' 找到URL: {pdf_url}")
                        break
                    elif 'arxiv.org/abs' in value:
                        # 转换abs链接为pdf链接
                        arxiv_id = value.split('/abs/')[-1].split('/')[0]
                        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                        print(f"  转换abs链接为PDF: {pdf_url}")
                        break
        
        if not pdf_url:
            print(f"  ❌ 未找到PDF链接")
            failed_count += 1
            continue
        
        # 生成文件名
        safe_filename = "".join(c for c in paper_id if c.isalnum() or c in ".-_") + ".pdf"
        file_path = output_path / safe_filename
        
        # 检查文件是否已存在
        if file_path.exists():
            print(f"  ✅ 文件已存在，跳过")
            success_count += 1
            continue
        
        # 下载PDF
        try:
            print(f"  📥 正在下载...")
            response = requests.get(pdf_url, headers=headers, timeout=30)
            response.raise_for_status()
            
            # 保存文件
            with open(file_path, 'wb') as f:
                f.write(response.content)
            
            file_size = file_path.stat().st_size
            print(f"  ✅ 下载成功 ({file_size:,} bytes)")
            success_count += 1
            
        except Exception as e:
            print(f"  ❌ 下载失败: {e}")
            failed_count += 1
            # 删除可能的部分下载文件
            if file_path.exists():
                file_path.unlink()
        
        # 添加延迟
        time.sleep(delay)
    
    print(f"\n下载完成！")
    print(f"✅ 成功: {success_count}")
    print(f"❌ 失败: {failed_count}")
    print(f"📁 文件保存在: {output_path.absolute()}")

# 使用示例
if __name__ == "__main__":
    # 直接运行下载
    download_qasper_pdfs_quick(
        json_file_path="qasper_data/qasper_test.json",  # 替换为你的文件路径
        output_dir="pdfs",
        delay=1
    )