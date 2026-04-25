import faiss
import json
from sentence_transformers import SentenceTransformer

# Load Assets
model = SentenceTransformer('BAAI/bge-m3')
index = faiss.read_index('vector_store/course_vectors.index')
with open('vector_store/course_metadata.json', 'r', encoding='utf-8') as f:
    metadata = json.load(f)

def quick_search(query, k=5):
    # Encode & Search
    q_vec = model.encode([query], normalize_embeddings=True)
    dist, indices = index.search(q_vec.astype('float32'), k)
    
    print(f"\nQuery: {query}")
    for i, idx in enumerate(indices[0]):
        print(f"{i+1}. {metadata[idx]['course_id']} {metadata[idx]['course_name_th']} (Score: {dist[0][i]:.4f})")

# ลองทดสอบ
quick_search("วิชาที่สอนเกี่ยวกับปัญญาประดิษฐ์และโครงข่ายประสาท")