"""
层级式向量数据库构建工具
扫描 raw_text 目录，为每篇文本构建组，保存层级式向量数据库。
"""

import os
import re
import pickle
import glob
import torch
import torch.nn.functional as F
import jieba.analyse
from rag_utils import (
    MODEL_DIR, VECTOR_DB_PATH,
    split_text_into_chunks, load_model, extract_keywords,
    vectorize_texts, compute_key_sum,
)


# ============ 构建配置 ============

RAW_TEXT_DIR = "./res/raw_text/"
BUILD_TOP_N = 4 # 构建时提取的关键词数量
MIN_CHARS = 30 # 每个文本段的最小字符数
MAX_CHARS = 120 # 每个文本段的最大字符数
CUT_PADDING = 30 # 剪切文本块时的 padding 长度

HEAD_WEIGHT = 1.5 # 首段及首块在向量计算中的权重
FORCE_REBUILD = True # 强制重建数据库


# ============ 构建逻辑 ============

def build_group(text_path: str, tokenizer, model) -> dict | None:
    """
    为单篇 raw 文本构建一个组：
      1. 读取文本 → 提取关键词 + 分块
      2. 关键词向量化 → 加权得到 key_sum
      3. 文本块向量化 → 减去 key_sum → 本地化向量
    """
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    fname = os.path.basename(text_path)

    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    first_para = paragraphs[0] if paragraphs else ""

    # 提取关键词
    keywords = extract_keywords(text, top_k=BUILD_TOP_N)

    # HEAD_WEIGHT: 首段中出现的关键词权重乘以 HEAD_WEIGHT
    if first_para:
        first_kw_set = set(jieba.analyse.extract_tags(first_para, topK=BUILD_TOP_N))
        keywords = [
            (kw, w * HEAD_WEIGHT if kw in first_kw_set else w)
            for kw, w in keywords
        ]

    print(f"  [{fname}] 关键词: {[(kw, round(w, 4)) for kw, w in keywords]}")

    if not keywords:
        print(f"  [{fname}] 警告: 未提取到关键词，跳过")
        return None

    # 分块
    chunks = split_text_into_chunks(text, min_chars=MIN_CHARS, max_chars=MAX_CHARS, cut_padding=CUT_PADDING)
    print(f"  [{fname}] 分块: {len(chunks)} 个片段")

    if not chunks:
        print(f"  [{fname}] 警告: 没有文本块，跳过")
        return None

    # 向量化文本块
    chunk_embeddings = vectorize_texts(chunks, tokenizer, model)    # (num_chunks, dim) 已归一化

    # HEAD_WEIGHT: 增强第一个文本块的向量
    chunk_embeddings[0] = chunk_embeddings[0] * HEAD_WEIGHT
    chunk_embeddings = F.normalize(chunk_embeddings, p=2, dim=1)

    # 计算 key_sum (首段关键词权重已被 HEAD_WEIGHT 增强)
    key_sum = compute_key_sum(keywords, tokenizer, model)           # (1, dim)

    # 本地化: 每个文本块向量减去 key_sum
    local_embeddings = chunk_embeddings - key_sum
    local_embeddings = F.normalize(local_embeddings, p=2, dim=1)

    return {
        "source_file": fname,
        "keywords": keywords,
        "key_sum": key_sum,
        "chunks": chunks,
        "local_embeddings": local_embeddings,
    }


def build_hierarchical_db(raw_text_dir: str, tokenizer, model) -> dict:
    """遍历 raw_text 目录下的所有 .txt 文件，为每个文件构建一个组。"""
    text_files = sorted(glob.glob(os.path.join(raw_text_dir, "*.txt")))
    if not text_files:
        raise FileNotFoundError(f"在 {raw_text_dir} 下未找到 .txt 文件")

    print(f"发现 {len(text_files)} 个文本文件，开始构建层级式向量数据库...\n")

    groups = []
    for text_path in text_files:
        group = build_group(text_path, tokenizer, model)
        if group is not None:
            groups.append(group)

    if not groups:
        raise RuntimeError("没有成功构建任何组，请检查 raw_text 目录。")

    # 全局 key_sum 矩阵，用于组别匹配
    group_key_sums = torch.cat([g["key_sum"] for g in groups], dim=0)   # (num_groups, dim)

    db = {
        "groups": groups,
        "group_key_sums": group_key_sums,
    }

    with open(VECTOR_DB_PATH, "wb") as f:
        pickle.dump(db, f)
    print(f"\n层级式向量数据库已保存至 {VECTOR_DB_PATH}")
    print(f"共 {len(groups)} 个组")
    for g in groups:
        print(f"  - {g['source_file']}: {len(g['chunks'])} 个片段, "
              f"关键词: {[kw for kw, _ in g['keywords']]}")
    return db


def print_db_summary(db: dict, max_chunk_preview: int = 100):
    """打印数据库中所有组的摘要信息。"""
    groups = db["groups"]
    print(f"\n{'='*60}")
    print(f"层级式向量数据库摘要 (共 {len(groups)} 个组)")
    print(f"{'='*60}")
    for gi, group in enumerate(groups):
        print(f"\n组 [{gi+1}] {group['source_file']}")
        print(f"  关键词: {[(kw, round(w, 4)) for kw, w in group['keywords']]}")
        print(f"  文本块数: {len(group['chunks'])}")
        for ci, chunk in enumerate(group["chunks"]):
            display = chunk.replace("\n", "↵ ")
            if len(display) > max_chunk_preview:
                display = display[:max_chunk_preview] + "..."
            print(f"    [{ci+1}] {display}")


# ============ 主流程 ============

if __name__ == "__main__":
    print("正在加载 embedding 模型...")
    tokenizer, model = load_model(MODEL_DIR)

    db = build_hierarchical_db(RAW_TEXT_DIR, tokenizer, model)
    print_db_summary(db)
