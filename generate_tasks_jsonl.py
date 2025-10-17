import pandas as pd
import json
import os

DATASET_ROOT = "./demo_data/pick_cherry_and_place_all"
PARQUET_FILE_PATH = os.path.join(DATASET_ROOT, "meta", "episodes", "chunk-000", "file-000.parquet")
OUTPUT_TASKS_JSONL = os.path.join(DATASET_ROOT, "meta", "tasks.jsonl")
TASK_FIELD = "tasks"  # Parquet 中任务信息的字段名

def main():
    print(f"正在读取元文件：{PARQUET_FILE_PATH}")
    try:
        df = pd.read_parquet(PARQUET_FILE_PATH)
        print(f"✅ 成功读取！共包含 {len(df)} 个 episode 的元数据")
    except Exception as e:
        print(f"❌ 读取失败：{str(e)}")
        return

    if TASK_FIELD not in df.columns:
        print(f"\n❌ 错误：Parquet 元数据中缺少 '{TASK_FIELD}' 字段")
        return

    print(f"\n正在生成 {OUTPUT_TASKS_JSONL}（含 task_index 字段）...")
    with open(OUTPUT_TASKS_JSONL, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            episode_index = int(row["episode_index"])
            task_info = row[TASK_FIELD]

            # 处理任务信息格式
            if isinstance(task_info, (dict, list)):
                task_info = json.dumps(task_info, ensure_ascii=False)
            else:
                task_info = str(task_info)

            # 🔴 核心修改：添加 task_index（所有 episode 属于同一任务，统一设为 0）
            task_entry = {
                "episode_index": episode_index,
                "task_index": 0,  # 任务唯一标识（单一任务场景固定为 0）
                "task": task_info
            }
            f.write(json.dumps(task_entry, ensure_ascii=False) + "\n")

    print(f"\n✅ 生成完成！{OUTPUT_TASKS_JSONL} 已包含 task_index 字段")
    print("\n前 2 行示例：")
    with open(OUTPUT_TASKS_JSONL, "r") as f:
        for i in range(2):
            line = f.readline().strip()
            if line:
                print(line)

if __name__ == "__main__":
    main()
