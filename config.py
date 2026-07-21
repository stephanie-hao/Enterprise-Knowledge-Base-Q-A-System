import os

# 模型配置
MODEL_NAME = "qwen2.5:7b"
EMBEDDING_MODEL_PATH = "BAAI/bge-small-zh-v1.5"

# RAG 参数优化
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

# 路径配置
DATA_DIR = os.path.join(os.getcwd(), "data")
VECTOR_DB_DIR = os.path.join(os.getcwd(), "vector_db")

# Prompt 策略
RAG_PROMPT_TEMPLATE = """你是一个专业的企业知识库助手。请根据以下提供的上下文内容回答用户的问题。
如果上下文中没有相关信息，请诚实地回答不知道，不要编造答案。
请保持回答的专业、准确和简洁。

上下文内容:
{context}

历史对话:
{chat_history}

用户问题:
{question}

回答:"""
