import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import numpy as np
import requests
import re

class ExplainableCourseAdvisor:
    def __init__(self, model_name='BAAI/bge-m3'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(self.device)
        self.encoder.eval()

    def get_internal_states(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.encoder(**inputs)
        cls_vec = F.normalize(outputs.last_hidden_state[:, 0], p=2, dim=1)
        return cls_vec, outputs.last_hidden_state, inputs

    def generate_explanation(self, query_text, top_courses, similarity_scores):
        query_vec, _, _ = self.get_internal_states(query_text)
        trash = {'นี้', 'จะ', 'ที่', 'ใน', 'ของ', 'การ', 'ความ', 'และ', 'หรือ', 'ให้', 'ได้', 'มี', 'เป็น', 'คือ', 'ว่า', 'ซึ่ง', 'ผู้', 'หัวข้อ', 'รายวิชา', 'เนื้อหา', 'ศึกษา', 'เรียน', 'ระดับ', 'ประกอบด้วย', 'ทบทวน', 'ทั่วไป', 'เริ่ม', 'จบ', 'สามารถ', 'อย่าง', 'of', 'and', 'the', 'in', 'to', 'for', 'is', 'are', 'with', 'on', 'required'}
        
        explanations = []
        for course in top_courses:
            raw_text = course.get('neural_data', {}).get('raw_text') or course.get('neural_data', {}).get('cleaned_syllabus_text', '')
            if not raw_text: 
                explanations.append([])
                continue

            _, token_states, inputs = self.get_internal_states(raw_text)
            token_states = F.normalize(token_states.squeeze(0), p=2, dim=1)
            scores = torch.matmul(token_states, query_vec.squeeze(0)).cpu().numpy()
            
            tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            word_scores = []
            seen = set()
            for t, s in zip(tokens, scores):
                clean_t = t.replace(' ', '').replace('##', '')
                if len(clean_t) > 1 and clean_t not in trash and not re.match(r'[^\w\s]', clean_t):
                    if clean_t not in seen:
                        word_scores.append({"token": clean_t, "relevance_score": float(s)})
                        seen.add(clean_t)
            
            explanations.append(sorted(word_scores, key=lambda x: x['relevance_score'], reverse=True)[:15])
        return explanations

class ReasoningGenerator:
    def __init__(self, ollama_url="http://localhost:11434/api/generate"):
        self.ollama_url = ollama_url
        self.model_name = "qwen2.5:1.5b"

    def generate(self, query, course_name, syllabus, degree_level):
        prompt = f"""[Task: Extract relevant syllabus snippets exactly]
Query: "{query}"
Syllabus: "{syllabus[:500]}"

Instruction: Extract 1-2 sentences directly from the Syllabus that are most relevant to the Query. 
Constraint: Do not add greetings. Do not write recommendations. Do not makeup information. Output only the extracted text.
Output:"""
        try:
            res = requests.post(self.ollama_url, json={
                "model": self.model_name, "prompt": prompt, "stream": False,
                "options": {"temperature": 0.1, "num_predict": 150}
            }, timeout=15)
            return res.json().get('response', '').strip()
        except: return "No detailed syllabus snippet available at this moment."

class QueryExpander:
    def __init__(self, ollama_url="http://localhost:11434/api/generate"):
        self.ollama_url = ollama_url
        self.model_name = "qwen2.5:1.5b"

    def expand(self, query):
        prompt = f"""[Task: Expand search query into relevant technical academic concepts]
Query: "{query}"
Constraint: 
1. Output ONLY technical keywords separated by comma. 
2. Provide as many keywords as necessary to fully capture the academic scope of the query.
3. Strictly NO generic words.
4. Do not provide any introductory text or explanations.

Example (Data Science): Machine Learning, Neural Networks, Data Mining, Supervised Learning, Model Evaluation, Feature Engineering
Output:"""
        try:
            res = requests.post(self.ollama_url, json={
                "model": self.model_name, 
                "prompt": prompt, 
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 150}
            }, timeout=10)
            return res.json().get('response', '').strip()
        except: return ""