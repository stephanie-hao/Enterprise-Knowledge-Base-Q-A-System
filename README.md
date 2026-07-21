# Qwen2.5-RAG 企业知识库问答系统

本项目是一个基于 **Qwen2.5 (7B)** 大模型、**LangChain** 框架和 **RAG (Retrieval-Augmented Generation)** 技术的企业级知识库问答系统。

## 🚀 核心特性

- **模型支持**: 集成 Qwen2.5 (通过 Ollama 本地部署) 提供强大的中英文理解与生成能力。
- **语义编码**: 使用 **BGE Embedding (bge-small-zh-v1.5)** 实现高精度的中文语义向量化。
- **高效检索**: 基于 **FAISS** 向量数据库，支持大规模文档片段的 Top-K 快速检索。
- **对话增强**: 结合 **Conversation Memory** 实现具备上下文理解的多轮对话。
- **RAG 优化**: 精心设计的 Prompt Engineering 策略，有效降低模型幻觉，提升回答的准确性与专业性。

## 🛠️ 技术栈

- **LLM**: Qwen2.5:7b (via Ollama)
- **Framework**: LangChain, LangChain-Community
- **Embedding**: HuggingFace BGE (BAAI/bge-small-zh-v1.5)
- **Vector DB**: FAISS
- **Data Handling**: PyPDF, python-docx

## 📂 项目结构

```
.
├── data/               # 存放原始文档 (txt, pdf, docx)
├── vector_db/          # 自动生成的向量索引 (git 已忽略)
├── config.py           # 系统参数配置
├── rag_system.py       # RAG 核心逻辑实现
├── main.py             # 交互式问答主程序
├── requirements.txt    # 依赖库列表
└── .gitignore          # Git 忽略文件配置
```

## ⚙️ 快速开始

### 1. 安装 Ollama 并运行 Qwen2.5
请确保已安装 [Ollama](https://ollama.com/) 并拉取模型：
```bash
ollama serve
ollama pull qwen2.5:7b
```

### 2. 安装 Python 依赖
建议使用虚拟环境：
```bash
pip install -r requirements.txt
```

### 3. 准备数据
将您的企业文档（支持 `.txt`, `.pdf`, `.docx`）放入 `data/` 文件夹中。

### 4. 运行问答系统
```bash
python main.py
```
首次运行会根据 `data/` 中的内容自动构建向量索引。

## 📝 贡献说明
欢迎提交 Issue 或 Pull Request 来优化本项目！
