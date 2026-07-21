import os
from typing import List
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
import config

class RAGSystem:
    def __init__(self):
        # 1. 初始化 Embedding 模型 (BGE)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_PATH,
            model_kwargs={'device': 'cuda'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # 2. 初始化 LLM (Qwen2.5 via Ollama)
        self.llm = OllamaLLM(model=config.MODEL_NAME)
        
        # 3. 初始化 内存 (Conversation Memory)
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            input_key="question"
        )
        
        # 4. 初始化 向量数据库
        self.vector_store = None
        self.load_vector_db()

    def process_documents(self):
        """文档加载与切分 (Chunking)"""
        print(f"正在从 {config.DATA_DIR} 加载文档...")
        
        # 支持多种格式加载
        loaders = {
            ".txt": TextLoader,
            ".pdf": PyPDFLoader,
            ".docx": UnstructuredWordDocumentLoader
        }
        
        documents = []
        for file in os.listdir(config.DATA_DIR):
            ext = os.path.splitext(file)[1]
            if ext in loaders:
                loader = loaders[ext](os.path.join(config.DATA_DIR, file))
                documents.extend(loader.load())
        
        if not documents:
            print("未发现有效文档。")
            return

        # 文本切分策略 (Chunk Size & Overlap 优化)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        print(f"文档切分完成，共生成 {len(chunks)} 个片段。")
        
        # 构建 FAISS 索引
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        self.vector_store.save_local(config.VECTOR_DB_DIR)
        print(f"向量索引已保存至 {config.VECTOR_DB_DIR}")

    def load_vector_db(self):
        """加载已存在的向量库"""
        if os.path.exists(os.path.join(config.VECTOR_DB_DIR, "index.faiss")):
            self.vector_store = FAISS.load_local(
                config.VECTOR_DB_DIR, 
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            print("成功加载本地向量库。")
        else:
            print("本地向量库不存在，请先调用 process_documents()。")

    def get_response(self, query: str):
        """生成增强回答 (RAG 流程)"""
        if not self.vector_store:
            return "请先加载文档并构建索引。"

        # 1. 向量检索 (Top-K 召回)
        docs = self.vector_store.similarity_search(query, k=config.TOP_K)
        context = "\n".join([doc.page_content for doc in docs])

        # 2. 构建 Prompt
        prompt = PromptTemplate(
            template=config.RAG_PROMPT_TEMPLATE,
            input_variables=["context", "chat_history", "question"]
        )

        # 3. 执行 LLM 生成
        chain = LLMChain(llm=self.llm, prompt=prompt, memory=self.memory)
        
        response = chain.run({
            "context": context,
            "question": query
        })
        
        return response, docs

if __name__ == "__main__":
    # 示例运行逻辑
    rag = RAGSystem()
    # rag.process_documents() # 初次运行需取消注释
    # print(rag.get_response("什么是企业知识库？"))
