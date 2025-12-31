import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"   # 国内镜像
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"          # Win 推荐关闭符号链接
import glob
from dotenv import load_dotenv
import chromadb
# 适配高版本 chromadb 的嵌入函数导入
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction as STEmbeddingFunction
from langchain_openai import ChatOpenAI
from pypdf import PdfReader

# 加载环境变量
load_dotenv()

# 全局配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-7797837b9bdc4c65bf1eed7a64d88fe2")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ========== 适配你的 DeepSeek 调用方式 ==========
def init_deepseek_llm():
    os.environ["DEEPSEEK_API_KEY"] = DEEPSEEK_API_KEY
    llm = ChatOpenAI(
        model=DEEPSEEK_MODEL,
        openai_api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=DEEPSEEK_BASE_URL,
        temperature=0.7
    )
    print(f"DeepSeek LLM 类型: {type(llm)}")
    return llm

# ========== 向量数据库初始化（适配高版本 chromadb） ==========
def init_chroma():
    """初始化高版本 Chroma 向量数据库"""
    # 改用适配的嵌入函数类名
    embed_func = STEmbeddingFunction(
        model_name=EMBEDDING_MODEL_NAME
    )
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = client.get_or_create_collection(
        name="tech_docs",
        embedding_function=embed_func
    )
    return collection

# ========== 文档处理/检索/问答逻辑（完全不变） ==========
def load_document(file_path):
    text = ""
    if file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        for page in reader.pages:
            text += page.extract_text() or ""
    elif file_path.endswith((".txt", ".md")):
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        print(f"不支持的文件格式：{file_path}")
    return text

def split_text(text, chunk_size=500, chunk_overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - chunk_overlap
    return chunks

def load_documents_to_chroma(collection, docs_dir="./documents"):
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir)
        print(f"文档目录 {docs_dir} 已创建，请放入技术文档后重新运行")
        return
    file_paths = glob.glob(os.path.join(docs_dir, "*"))
    if not file_paths:
        print(f"文档目录 {docs_dir} 中暂无文件，请放入技术文档后重新运行")
        return
    for file_path in file_paths:
        if os.path.isdir(file_path):
            continue
        print(f"正在处理文档：{file_path}")
        doc_text = load_document(file_path)
        if not doc_text:
            continue
        text_chunks = split_text(doc_text)
        chunk_ids = [f"{os.path.basename(file_path)}_{i}" for i in range(len(text_chunks))]
        collection.add(
            documents=text_chunks,
            ids=chunk_ids
        )
    print(f"文档处理完成，共加载 {len(file_paths)} 个文件")

def retrieve_relevant_docs(collection, query, top_k=3):
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    relevant_docs = results["documents"][0] if results["documents"] else []
    return "\n\n".join(relevant_docs)

def rag_qa(llm, collection, query):
    relevant_docs = retrieve_relevant_docs(collection, query)
    prompt = f"""
    请基于以下参考文档回答问题，优先使用文档中的信息，如果文档中没有相关信息，再使用你的自有知识。
    参考文档：
    {relevant_docs}
    用户问题：{query}
    """
    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"调用DeepSeek API失败：{str(e)}"

def interactive_chat(llm, collection):
    print("=== DeepSeek RAG 辅助开发工具（LangChain版） ===")
    print("输入 'exit' 或 'quit' 退出程序\n")
    while True:
        query = input("请输入你的问题：")
        if query.lower() in ["exit", "quit"]:
            print("程序退出")
            break
        if not query.strip():
            print("问题不能为空，请重新输入")
            continue
        print("正在思考中...")
        answer = rag_qa(llm, collection, query)
        print("\n=== 回答 ===")
        print(answer)
        print("-" * 50 + "\n")

def view_all_chroma_docs():
    """查看向量数据库中的所有文档数据"""
    collection = init_chroma()
    results = collection.get()
    
    print(f"共检索到 {len(results['ids'])} 条文档：")
    print("-" * 50)
    
    for i, (doc_id, doc_content) in enumerate(zip(results['ids'], results['documents'])):
        print(f"文档ID {i+1}: {doc_id}")
        print(f"内容预览: {doc_content[:100]}..." if len(doc_content) > 100 else f"内容: {doc_content}")
        print("-" * 50)
    
    return results

def view_chroma_vectors(n=3):
    """查看文档的向量表示（仅前N条）"""
    collection = init_chroma()
    results = collection.get(limit=n, include=['embeddings'])
    
    print(f"前 {n} 条文档的向量表示：")
    print("-" * 50)
    
    for doc_id, vector in zip(results['ids'], results['embeddings']):
        print(f"文档ID: {doc_id}")
        print(f"向量维度: {len(vector)}")
        print(f"向量前10个元素: {vector[:10]}...")  # 只显示前10个元素
        print("-" * 50)
    
    return results
# ========== 主函数 ==========
if __name__ == "__main__":
    llm = init_deepseek_llm()
    chroma_collection = init_chroma()
    load_documents_to_chroma(chroma_collection)
    view_all_chroma_docs()
    view_chroma_vectors(n=3)
    interactive_chat(llm, chroma_collection)