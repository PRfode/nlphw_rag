"""
RAG 共享工具模块 向量化、文本分块、关键词提取等
"""

import re
import pickle
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import jieba.analyse


# ============ 配置 ============

MODEL_DIR = "./text2vec_model/bge-small-zh-v1.5/"
VECTOR_DB_PATH = "./res/vec_text/hierarchical_vector_db.pkl"


# ============ 文本分块 ============

def split_text_into_chunks(
    text: str,
    min_chars: int = 50,
    max_chars: int = 200,
    cut_padding: int = 30,
) -> list[str]:
    """
    将文本按句子分割成文本块。
    规则:
    - 顺序读取句子（以句末符分隔），每个句子后检查是否需要分割。
    - 若当前块（含当前句子）长度短于 min_chars，则继续合并不分割。
    - 若句子长于 max_chars，截断到 max_chars 作为一个块，
      保留块末 cut_padding 长度的文本到下一个块，防止重要文本被截断。
    """
    sentences = re.split(r'(?<=[。！？；\n])', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    # print(sentences)

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # 处理超长句子
        if len(sentence) > max_chars:
            cur_sentence = sentence
            while len(cur_sentence) > max_chars:
                # 提交已有块
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""

                # 截断当前句子
                first_part = cur_sentence[:max_chars]
                chunks.append(first_part)

                # 保留重叠部分作为下一个块的开始
                cur_sentence = cur_sentence[max_chars - cut_padding:]
            
            if len(cur_sentence) < min_chars:
                cur_sentence = sentence[len(sentence) - min_chars - 1:]# 截断
            chunks.append(cur_sentence) # 无法分割，直接作为新块
            current_chunk = ""
            continue

        # 正常长度句子：尝试加入当前块
        candidate = current_chunk + sentence

        # 如果加入后的长度达到阈值，则分割
        if len(candidate) >= min_chars:
            chunks.append(candidate)
            current_chunk = ""   # 新块从头开始
        else:
            # 否则继续合并
            current_chunk = candidate

    # 处理剩余内容
    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ============ 向量化工具 ============

def mean_pooling(model_output, attention_mask):
    """对 BERT 输出做平均池化，得到句向量。"""
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


def load_model(model_dir: str = MODEL_DIR):
    """加载本地 sentence embedding 模型。"""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir)
    model.eval()
    return tokenizer, model


def extract_keywords(text: str, top_k: int) -> list[tuple[str, float]]:
    """使用jieba提取关键词及其权重。"""
    return jieba.analyse.extract_tags(text, topK=top_k, withWeight=True)


def vectorize_texts(texts: list[str], tokenizer, model) -> torch.Tensor:
    """将文本列表批量向量化，返回归一化后的向量矩阵 (n, dim)。"""
    if not texts:
        return torch.empty(0, 0)
    encoded = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        model_output = model(**encoded)
    embeddings = mean_pooling(model_output, encoded["attention_mask"])
    embeddings = F.normalize(embeddings, p=2, dim=1)
    return embeddings


def compute_key_sum(keywords: list[tuple[str, float]], tokenizer, model) -> torch.Tensor:
    """
    将关键词向量化并按权重加权求和，得到 key_sum。
    返回归一化后的 key_sum 向量 (1, dim)。
    """
    if not keywords:
        return None

    words = [kw for kw, _ in keywords]
    weights = torch.tensor([w for _, w in keywords])

    embeddings = vectorize_texts(words, tokenizer, model) # (num_kw, dim)
    key_sum = torch.matmul(weights, embeddings) # (dim,)
    key_sum = key_sum / weights.sum() # 加权平均
    key_sum = F.normalize(key_sum.unsqueeze(0), p=2, dim=1) # (1, dim)
    return key_sum


# ============ 数据库加载 ============

def load_hierarchical_db(path: str = VECTOR_DB_PATH) -> dict:
    """从磁盘加载层级式向量数据库。"""
    with open(path, "rb") as f:
        db = pickle.load(f)
    print(f"hierarchical vector database loaded with {len(db['groups'])} groups.")
    return db
