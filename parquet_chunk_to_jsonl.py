import pandas as pd
import json
import os

DATASET_ROOT = "./demo_data/pick_cherry_and_place_all"
PARQUET_FILE_PATH = os.path.join(DATASET_ROOT, "meta", "episodes", "chunk-000", "file-000.parquet")
OUTPUT_JSONL = os.path.join(DATASET_ROOT, "meta", "episodes.jsonl")

# 字段映射（保留原字段，同时添加 data_path）
FIELD_MAPPING = {
    "episode_index": "episode_index",
    "length": "length",
    "chunk_index": "data/chunk_index",
    "file_index": "data/file_index"
}

def main():
    try:
        df = pd.read_parquet(PARQUET_FILE_PATH)
        print(f"✅ 读取元数据成功，共 {len(df)} 个 episode")
    except Exception as e:
        print(f"❌ 读取失败：{e}")
        return

    print(f"正在生成含 data_path 的 episodes.jsonl...")
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            # 提取字段值
            chunk_idx = int(row[FIELD_MAPPING["chunk_index"]])
            file_idx = int(row[FIELD_MAPPING["file_index"]])
            
            # 生成 data_path（与模板格式完全一致：chunk-000/file-000.parquet）
            data_path = f"data/chunk-{chunk_idx:03d}/file-{file_idx:03d}.parquet"
            
            # 组装 episode 信息（含 data_path）
            episode_info = {
                "episode_index": int(row[FIELD_MAPPING["episode_index"]]),
                "length": int(row[FIELD_MAPPING["length"]]),
                "chunk_index": chunk_idx,  # 保留原字段
                "file_index": file_idx,    # 保留原字段
                "data_path": data_path,    # 🔴 新增：直接指定数据路径
                "episode_id": f"episode_{int(row[FIELD_MAPPING['episode_index']])}"
            }
            f.write(json.dumps(episode_info, ensure_ascii=False) + "\n")

    print(f"\n✅ 生成完成！前 1 行示例：")
    with open(OUTPUT_JSONL, "r") as f:
        print(f.readline().strip())

if __name__ == "__main__":
    main()
