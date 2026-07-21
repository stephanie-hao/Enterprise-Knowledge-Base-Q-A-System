from rag_system import RAGSystem
import os

def main():
    rag = RAGSystem()
    
    # 检查是否需要处理文档
    if not os.path.exists(os.path.join("vector_db", "index.faiss")):
        print("首次运行，正在构建向量索引...")
        rag.process_documents()
    
    print("\n" + "="*50)
    print("欢迎使用企业知识库问答系统 (Qwen2.5 + RAG)")
    print("输入 'quit' 或 'exit' 退出系统。")
    print("="*50)

    while True:
        query = input("\n用户: ")
        if query.lower() in ['quit', 'exit']:
            break
        
        if not query.strip():
            continue
            
        try:
            print("正在检索并生成回答...", end="\r")
            response, source_docs = rag.get_response(query)
            print(" "*30, end="\r") # 清除加载提示
            
            print(f"助手: {response}")
            
            # 显示参考来源 (可选)
            print("\n[参考来源]:")
            for i, doc in enumerate(source_docs):
                source = os.path.basename(doc.metadata.get('source', '未知'))
                print(f"  {i+1}. {source} (内容片段: {doc.page_content[:50]}...)")
                
        except Exception as e:
            print(f"发生错误: {e}")

if __name__ == "__main__":
    main()
