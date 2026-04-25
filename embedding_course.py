import json
import torch
from sentence_transformers import SentenceTransformer
import faiss
import os

MODEL_NAME = 'BAAI/bge-m3'
INPUT_FILE = 'final_neuro_symbolic_data.json'
OUTPUT_DIR = 'vector_store'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SentenceTransformer(MODEL_NAME, device=device)

with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    courses = json.load(f)

corpus = [item['neural_data']['cleaned_syllabus_text'] for item in courses]

print(f"Encoding {len(corpus)} courses on {device}...")
embeddings = model.encode(
    corpus, 
    batch_size=16, 
    show_progress_bar=True, 
    convert_to_numpy=True, 
    normalize_embeddings=True
)

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings.astype('float32'))
faiss.write_index(index, os.path.join(OUTPUT_DIR, 'course_vectors.index'))

metadata = [item['symbolic_data'] for item in courses]
with open(os.path.join(OUTPUT_DIR, 'course_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("Embedding successfully completed.")