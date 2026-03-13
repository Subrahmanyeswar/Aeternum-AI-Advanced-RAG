import os
import uuid
import ollama
from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, PointStruct
from langchain_text_splitters import RecursiveCharacterTextSplitter
from flashrank import Ranker, RerankRequest

# --- 1. CONFIGURATION ---
DOCS_DIR = "docs"
COLLECTION_NAME = "advanced_research_papers"
EMBED_MODEL = "mxbai-embed-large"
LLM_MODEL = "llama3"

# Initialize Client and Reranker
client = QdrantClient(path="qdrant_db")
ranker = Ranker() 

def get_sparse_vector(text):
    """Corrected: Merges duplicate indices to satisfy Qdrant validation"""
    words = text.lower().split()
    index_map: dict[int, int] = {}
    for w in words:
        # Simple hashing for local keyword matching
        idx = abs(hash(w)) % 10000 
        index_map[idx] = index_map.get(idx, 0) + 1
    
    # Qdrant requires sorted unique indices
    sorted_indices = sorted(index_map.keys())
    values = [float(index_map[i]) for i in sorted_indices]
    return models.SparseVector(indices=sorted_indices, values=values)

def setup_db(force_recreate=False):
    """Initializes Hybrid Collection (Dense + Sparse)"""
    if force_recreate and client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": VectorParams(size=1024, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=models.SparseIndexParams(on_disk=False))
            }
        )

def ingest_documents():
    """Step 1: Hybrid Indexing with Smart Chunking"""
    if not os.path.exists(DOCS_DIR):
        print(f"Error: {DOCS_DIR} folder not found.")
        return

    print("\n" + "="*30 + "\nSTARTING HYBRID INGESTION\n" + "="*30)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    for file in os.listdir(DOCS_DIR):
        if file.endswith(".txt"):
            print(f"Deep Indexing: {file}")
            with open(os.path.join(DOCS_DIR, file), 'r', encoding='utf-8') as f:
                content = f.read()
            
            chunks = splitter.split_text(content)
            for chunk in chunks:
                # Dense (Semantic) + Sparse (Keyword)
                dense_vec = ollama.embeddings(model=EMBED_MODEL, prompt=chunk, keep_alive=-1)['embedding']
                sparse_vec = get_sparse_vector(chunk)
                
                client.upsert(
                    collection_name=COLLECTION_NAME,
                    points=[PointStruct(
                        id=str(uuid.uuid4()),
                        vector={"dense": dense_vec, "sparse": sparse_vec},
                        payload={"text": chunk, "source": file}
                    )]
                )
    print("✅ Indexing Successful!")

def run_chat():
    """Step 2: Hybrid Search -> RRF -> Rerank -> LLM"""
    print("\n" + "="*30 + "\nADVANCED RAG READY\n" + "="*30)
    ollama.embeddings(model=EMBED_MODEL, prompt="warmup", keep_alive=-1)

    while True:
        query = input("\n[QUERY]: ")
        if query.lower() in ['exit', 'quit']: break
        
        q_dense = ollama.embeddings(model=EMBED_MODEL, prompt=query, keep_alive=-1)['embedding']
        q_sparse = get_sparse_vector(query)

        # Hybrid Retrieval using Reciprocal Rank Fusion (RRF)
        search_res = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=q_dense, using="dense", limit=20),
                models.Prefetch(query=q_sparse, using="sparse", limit=20),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=15
        ).points
        
        # Second-Stage Reranking
        passages = [{"id": i, "text": hit.payload['text']} for i, hit in enumerate(search_res)]
        rerank_results = ranker.rerank(RerankRequest(query=query, passages=passages))
        
        context = "\n\n".join([r['text'] for r in rerank_results[:5]])
        sources = list(set([search_res[r['id']].payload['source'] for r in rerank_results[:5]]))

        prompt = f"""Answer ONLY using the context below. 
If the answer is not present, say: "Answer not found in the provided documents."

Context:
{context}

Question:
{query}"""

        print("Thinking...")
        response = ollama.generate(model=LLM_MODEL, prompt=prompt, keep_alive=-1, options={"temperature": 0})
        
        print("\n--- ANSWER ---")
        print(response['response'])
        print(f"\n📚 Sources: {', '.join(sources)}")

if __name__ == "__main__":
    # Use force_recreate=True only if you want to wipe the DB and re-index
    setup_db(force_recreate=True)
    ingest_documents()