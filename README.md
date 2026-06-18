# NLP RAG: Hierarchical Vector Retrieval-Augmented Generation System

一个基于层级式向量检索的中文RAG（Retrieval-Augmented Generation）问答系统。
系统利用 `jieba` 进行中文关键词提取，并设计了一种 **双层层级式（关键词概要 → 文本块）** 向量检索结构，兼顾检索效率与准确率。
文本向量化采用 sentence transformer 类模型（默认使用 `bge-small-zh-v1.5`，可替换为其他兼容模型）。

## 核心设计

### 层级式向量数据库

系统将每篇文档组织为一个**组（Group）**，每个组包含：

- **key_sum**：文档关键词的 TF-IDF 加权和向量，作为整篇文档的语义概要
- **文本块列表**：文档被切分为若干文本块，每个块独立向量化
- **本地化块向量**：每个文本块向量减去所属组的 key_sum，消除组间语义偏移

### 双阶段检索

1. **组级别**：将查询的 key_sum 与所有组的 key_sum 计算余弦相似度，快速定位最相关文档（计算量与文档数成正比）。
2. **块级别**：将查询 key_sum 减去目标组 key_sum 进行"本地化"，再与组内所有本地化块向量计算相似度，精确定位相关内容片段。

### 文本分块策略

- 以句末标点（。！？；）为天然分割点，按句子顺序读取
- **最小长度保护**：块字符数不足阈值（默认30）时继续合并，避免碎片块
- **截断重叠**：超长句子截断后，保留尾部字符（默认30）到下一块起始，防止信息割裂

### 首段加权机制

首段中的关键词权重乘以系数（默认1.5），同时首块的向量也乘以相同系数，使系统更关注文档的概要性信息。

## 项目文件

| 文件 | 说明 |
|------|------|
| `build_db.py` | 向量数据库构建工具：读取 `res/raw_text/` 下的 `.txt` 文件，构建层级式向量数据库 |
| `query.py` | RAG 问答查询工具：加载数据库，执行交互式问答 |
| `rag_utils.py` | 共享工具模块：文本分块、向量化、关键词提取、数据库加载等 |
| `requirements.txt` | Python 依赖（openai, transformers[torch]） |

## 使用

### 环境要求

- Python >= 3.10
- PyTorch >= 2.6（推荐）
- conda 环境（推荐）

### 安装

```bash
pip install -r requirements.txt
```

如果失败请逐个自行安装依赖。


### 下载模型

本系统使用 sentence transformer 模型进行文本向量化，默认使用 `bge-small-zh-v1.5`（轻量、适合中文）。
> 你也可以在 `rag_utils.py` 中修改 `MODEL_DIR` 路径，替换为其他兼容的嵌入模型（如 `bge-base-zh-v1.5`、`m3e-base` 等）。

在 [modelscope/bge-small-zh-v1.5](https://www.modelscope.cn/models/chinapkulxh/bge-small-zh-v1.5/files) 下载模型文件并解压到 `text2vec_model/bge-small-zh-v1.5/` 目录。一定要包含以下几份文件：

```
vocab.txt
config.json
special_tokens_map.json
tokenizer_config.json
tokenizer.json
model.safetensors
```


### 配置 API Key

系统通过 DeepSeek API 调用大语言模型生成答案。配置方式：

**Windows (PowerShell)**：
```powershell
$env:NLP_HW_DEEKSEEK_API_KEY="<your_api_key>"
```

**Linux/macOS**：
```bash
export NLP_HW_DEEKSEEK_API_KEY="<your_api_key>"
```

### 准备文本数据

在 `res/raw_text/` 目录下放置 `.txt` 文件作为知识来源。
> 注意：不同段落之间需要用**空行**分隔。

### 构建向量数据库

```bash
python build_db.py
```

### 启动问答

```bash
python query.py
```

支持的命令行选项（修改 `query.py` 中的配置常量）：
- `HIDE_PROCESS = True`：隐藏检索过程，仅显示答案
- `DEBUG_NO_ANSWER = True`：仅检索不调用 LLM（调试用）

## 测试数据

- `res/raw_text/363.txt` — 中山大学人工智能学院介绍（来源：[sai.sysu.edu.cn](https://sai.sysu.edu.cn/basic/393)）
- `res/raw_text/mcdesc.txt` — 《我的世界》游戏介绍（来源：[zh.minecraft.wiki](https://zh.minecraft.wiki/w/Minecraft)）