import os
import json
from datasets import load_dataset

def download_tatqa(splits=["train", "validation", "test"]):
    # 使用正确的数据集名称（第一段代码中已验证可用）
    dataset_name = "next-tat/TAT-QA"
    
    for split in splits:
        print(f"正在加载 {dataset_name} 的 {split} 分割...")
        try:
            dataset = load_dataset(dataset_name, split=split)
        except Exception as e:
            print(f"加载 {split} 失败: {e}")
            continue
        
        # 将整个 dataset 转为可序列化的 Python 列表（保留所有原始字段）
        serializable = [dict(item) for item in dataset]
        
        # 保存为 JSON 文件
        os.makedirs("data/tatqa/raw", exist_ok=True)
        output_path = f"data/tatqa/raw/{split}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        
        print(f"已保存 {len(serializable)} 条样本到 {output_path}")
    
    # 如果需要合并所有 split 到一个文件，可以取消下面注释
    # all_data = []
    # for split in splits:
    #     with open(f"data/tatqa/raw/{split}.json", "r", encoding="utf-8") as f:
    #         all_data.extend(json.load(f))
    # with open("data/tatqa/raw/tatqa_all.json", "w", encoding="utf-8") as f:
    #     json.dump(all_data, f, indent=2, ensure_ascii=False)
    # print(f"合并后总样本数: {len(all_data)}")

if __name__ == "__main__":
    download_tatqa()