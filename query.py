"""
层级式向量数据库查询工具
加载已构建的层级式向量数据库，执行交互式 RAG 问答。
"""

import os
import torch
import torch.nn.functional as F
from openai import OpenAI
from rag_utils import (
    MODEL_DIR, VECTOR_DB_PATH,
    load_model, load_hierarchical_db,
    extract_keywords, vectorize_texts, compute_key_sum,
)


# ============ 查询配置 ============

QUERY_KEYWORD_TOP_N = 6 # 查询时提取的关键词数量
QUERY_RETURN_TOP_N = 2 # 检索返回数量

HIDE_PROCESS = False # 设为 True 隐藏检索过程
DEBUG_NO_ANSWER = False # 设为 True 仅检索不进行LLM对话

LLM_MODEL_NAME = "deepseek-v4-flash"

DEEPSEEK_API_KEY = os.getenv("NLP_HW_DEEKSEEK_API_KEY", None)
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
if DEEPSEEK_API_KEY is None:
    raise ValueError("请在环境变量中设置 NLP_HW_DEEKSEEK_API_KEY")

# ============ 层级式检索 ============

def retrieve_hierarchical(
    db: dict, query: str, tokenizer, model, top_k: int = QUERY_KEYWORD_TOP_N
) -> list[tuple[str, float, str]]:
    """
    层级式检索
    """
    # 1. 提取查询关键词，计算 query_key_sum
    query_keywords = extract_keywords(query, top_k=QUERY_KEYWORD_TOP_N)
    if not HIDE_PROCESS:
        print(f"Query keywords: {[(kw, round(w, 4)) for kw, w in query_keywords]}")

    if not query_keywords:
        raise ValueError("查询关键词为空，无法检索。")

    query_key_sum = compute_key_sum(query_keywords, tokenizer, model)

    # 2. 匹配最接近的组
    group_sims = torch.matmul(query_key_sum, db["group_key_sums"].t()).squeeze(0)
    best_group_idx = torch.argmax(group_sims).item()
    best_group = db["groups"][best_group_idx]
    if not HIDE_PROCESS:
        print(f"Matched: {best_group['source_file']} (sim: {group_sims[best_group_idx].item():.4f})")

    # 3. 本地化查询向量
    query_local = query_key_sum - best_group["key_sum"]
    query_local = F.normalize(query_local, p=2, dim=1) # (1, dim)

    # 4. 组内匹配
    inner_sims = torch.matmul(query_local, best_group["local_embeddings"].t()).squeeze(0)
    top_k_actual = min(top_k, len(inner_sims))
    top_indices = torch.topk(inner_sims, k=top_k_actual).indices.tolist()

    results = [
        (best_group["chunks"][i], inner_sims[i].item(), best_group["source_file"])
        for i in top_indices
    ]
    return results


# ============ RAG 问答 ============

def ask_rag(question: str, db: dict, tokenizer, model, top_k: int = QUERY_RETURN_TOP_N) -> str:
    """层级检索 + 增强提示 + API"""
    results = retrieve_hierarchical(db, question, tokenizer, model, top_k=top_k)

    if not HIDE_PROCESS:
        print(f"\n{len(results)} relevant chunks retrieved:")
        for i, (chunk, score, source) in enumerate(results):
            display = chunk.replace("\n", "↵ ")
            print(f"  [{i+1}]({score:.4f} | {source}) | {display[:60]}...")

    if not DEBUG_NO_ANSWER:
        context = "\n\n".join(
            f"[参考片段 {i+1} (来源: {source})] {chunk}"
            for i, (chunk, _, source) in enumerate(results)
        )

        system_prompt = (
            "你是一个乐于助人的助手。请根据以下提供的参考信息，准确回答用户的问题。\n"
            "如果参考信息中包含答案，请基于参考信息组织回答；"
            "如果参考信息不足以回答问题，请如实告知。\n\n"
            f"[参考信息]\n{context}"
        )

        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            stream=False,
            # temperature=0 if DETERMINED_ANSWER else 1,
        )
        return response.choices[0].message.content



if __name__ == "__main__":
    print("Embedding model loading...")
    tokenizer, model = load_model(MODEL_DIR)

    db = load_hierarchical_db(VECTOR_DB_PATH)

    print("\n" + "=" * 60)
    print("RAG system ready.(PUT exit TO EXIT)")
    print("=" * 60)

    while True:
        question = input("\n⇩ Ask: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            print("· Close down...")
            break
        if not question:
            continue

        answer = ask_rag(question, db, tokenizer, model, top_k=QUERY_RETURN_TOP_N)
        print(f"⇨ Answer: {answer}")
