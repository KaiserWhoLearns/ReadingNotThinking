import requests
import json
import os
import time
from tqdm import tqdm

os.makedirs("qasper_data", exist_ok=True)

def get_split_size(split_name):
    """获取数据集大小"""
    url = "https://datasets-server.huggingface.co/size"
    params = {
        "dataset": "allenai/qasper",
        "config": "qasper",
        "split": split_name
    }
    response = requests.get(url, params=params)
    if response.status_code == 200:
        data = response.json()
        return data.get("size", {}).get("num_rows", None)
    return None

def download_qasper_split(split_name, batch_size=100):
    """通过HF Datasets Server API下载完整数据集"""
    
    base_url = "https://datasets-server.huggingface.co/rows"
    all_data = {}
    offset = 0
    
    # 获取总数
    total_rows = get_split_size(split_name)
    print(f"\n正在下载 {split_name} 数据集 (预计 {total_rows} 篇论文)...")
    
    pbar = tqdm(total=total_rows) if total_rows else None
    
    while True:
        params = {
            "dataset": "allenai/qasper",
            "config": "qasper",
            "split": split_name,
            "offset": offset,
            "length": batch_size
        }
        
        try:
            response = requests.get(base_url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            rows = data.get("rows", [])
            
            if not rows:
                break
            
            # 处理每一行数据
            for row in rows:
                row_data = row["row"]
                paper_id = row_data["id"]
                all_data[paper_id] = {
                    "title": row_data.get("title", ""),
                    "abstract": row_data.get("abstract", ""),
                    "full_text": row_data.get("full_text", []),
                    "qas": row_data.get("qas", [])
                }
            
            if pbar:
                pbar.update(len(rows))
            
            # 检查是否还有更多数据
            if len(rows) < batch_size:
                break
            
            offset += batch_size
            
            # 避免请求过快
            time.sleep(0.1)
            
        except requests.exceptions.RequestException as e:
            print(f"\n请求错误: {e}")
            print("等待5秒后重试...")
            time.sleep(5)
            continue
    
    if pbar:
        pbar.close()
    
    print(f"✓ {split_name}: 共 {len(all_data)} 篇论文")
    return all_data

# 下载所有splits
splits = ["train", "validation", "test"]

for split in splits:
    data_dict = download_qasper_split(split, batch_size=100)
    
    filename = f"qasper_data/qasper_{split}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data_dict, f, indent=2, ensure_ascii=False)
    
    file_size = os.path.getsize(filename) / (1024 * 1024)  # MB
    print(f"  保存至：{filename} ({file_size:.2f} MB)\n")

print("=" * 50)
print("全部完成！")