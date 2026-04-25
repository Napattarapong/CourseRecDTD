import json
import torch
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import MultipleNegativesRankingLoss
from torch.utils.data import DataLoader

def load_training_data(json_path):
    print(f"[INFO] Loading training dataset from {json_path}...")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    train_examples = []
    for item in data:
        train_examples.append(InputExample(texts=[item['query'], item['document']]))
        
    print(f"[INFO] Loaded {len(train_examples)} training pairs.")
    return train_examples

def train_model():
    model_name = 'airesearch/wangchanberta-base-att-spm-uncased'
    output_path = './wangchanberta-course-advisor-tuned'
    
    print(f"[INFO] Downloading/Loading Base Model: {model_name}...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] Using device: {device}")
    
    model = SentenceTransformer(model_name, device=device)
    
    # [FIX] ตัดข้อความส่วนเกินเพื่อป้องกัน CUDA device-side assert (Index out of bounds)
    model.max_seq_length = 400 
    
    train_examples = load_training_data('wangchan_training_data.json')
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=8) 
    
    print("[INFO] Configuring MultipleNegativesRankingLoss...")
    train_loss = MultipleNegativesRankingLoss(model=model)
    
    print("[INFO] Starting Fine-Tuning Process...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=3,
        warmup_steps=100,
        output_path=output_path,
        show_progress_bar=True
    )
    
    print(f"[SUCCESS] Fine-tuned model successfully saved to '{output_path}'")

if __name__ == "__main__":
    train_model()