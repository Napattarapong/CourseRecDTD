import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from transformers import AutoTokenizer, AutoModel
import numpy as np
import requests
from pythainlp.tokenize import word_tokenize as pythai_word_tokenize

class DTDHead(nn.Module):
    def __init__(self, input_dim=768):
        super(DTDHead, self).__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.activation = nn.LeakyReLU(0.1)
        self.fc2 = nn.Linear(512, 1)

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x)))

class ReasoningGenerator:
    def __init__(self, ollama_url="http://localhost:11434/api/generate"):
        self.ollama_url = ollama_url
        self.model_name = "qwen2.5:1.5b"

    def generate(self, query, course_name, syllabus_text):
        if not syllabus_text: return f"รายวิชานี้มีความเกี่ยวข้องกับหัวข้อ {query}"
        short_syl = (syllabus_text[:800] + '...') if len(syllabus_text) > 800 else syllabus_text
        prompt = f"""วิเคราะห์ Syllabus: "{short_syl}"\nหัวข้อสืบค้น: "{query}"\nชื่อวิชา: "{course_name}"\nคำสั่ง: เขียนบทวิเคราะห์ 2-3 ประโยค อธิบายว่าวิชานี้ตอบโจทย์ผู้ใช้ในเรื่อง "{query}" อย่างไร ห้ามตอบเป็นคำถาม ห้ามตอบวนซ้ำ และต้องจบประโยคอย่างสมบูรณ์ ตอบเป็นภาษาไทยเท่านั้น"""
        
        try:
            res = requests.post(self.ollama_url, json={"model": self.model_name, "prompt": prompt, "stream": False, "options": {"temperature": 0.3, "num_predict": 400, "stop": ["\n\n", "User:"]}}, timeout=20)
            if res.status_code == 200:
                text = res.json().get('response', '').strip()
                return text if len(text) > 10 else f"เนื้อหาวิชานี้ครอบคลุมหัวข้อ {query}"
            return f"แนะนำวิชานี้ตามความสอดคล้องกับหัวข้อ {query}"
        except:
            return f"ระบบพบความเชื่อมโยงระหว่างเนื้อหาวิชากับคำค้นหา {query}"

class ExplainableCourseAdvisor:
    # [อัปเดต] เรียกใช้โมเดลที่ผ่านการ Fine-tune แล้วจากเครื่อง Local
    def __init__(self, model_name='./wangchanberta-course-advisor-tuned'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, dtype=torch.float16).to(self.device)
        self.dtd_head = DTDHead(input_dim=768).to(self.device)
        self.encoder.eval()

    def get_internal_states(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=400, return_offsets_mapping=True)
        input_ids, attention_mask = inputs['input_ids'].to(self.device), inputs['attention_mask'].to(self.device)
        with torch.no_grad():
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        cls_vec = F.normalize(outputs.last_hidden_state[:, 0], p=2, dim=1)
        return cls_vec, outputs.last_hidden_state, inputs['offset_mapping'][0].cpu().numpy(), text

    def dtd_backprop_logic(self, x, relevance_output):
        eps = 1e-9
        def relprop_z_plus(layer, input_data, relevance_in):
            w_pos = torch.clamp(layer.weight.data, min=0)
            z = F.linear(input_data, w_pos) + eps
            return input_data * F.linear(relevance_in / z, w_pos.t())

        def relprop_z_beta(layer, input_data, relevance_in):
            w = layer.weight.data
            w_pos, w_neg = torch.clamp(w, min=0), torch.clamp(w, max=0)
            l, h = torch.ones_like(input_data) * -1.0, torch.ones_like(input_data) * 1.0
            z = F.linear(input_data, w) - F.linear(l, w_pos) - F.linear(h, w_neg) + eps
            return input_data * F.linear(relevance_in / z, w.t()) - l * F.linear(relevance_in / z, w_pos.t()) - h * F.linear(relevance_in / z, w_neg.t())

        x_fc1 = self.dtd_head.fc1(x)
        r_hidden = relprop_z_plus(self.dtd_head.fc2, self.dtd_head.activation(x_fc1), relevance_output)
        return relprop_z_beta(self.dtd_head.fc1, x, r_hidden)

    def generate_explanation(self, query_text, top_courses, similarity_scores):
        course_vectors, data_list = [], []
        for course in top_courses:
            raw_text = course['neural_data']['raw_text']
            vec, token_emb, offsets, _ = self.get_internal_states(raw_text)
            course_vectors.append(vec)
            data_list.append((vec, token_emb, offsets, raw_text))
            
        X = torch.cat(course_vectors, dim=0).float().to(self.device)
        y = torch.tensor(similarity_scores, dtype=torch.float32).unsqueeze(1).to(self.device)
        
        self.dtd_head = DTDHead(input_dim=768).to(self.device)
        optimizer = optim.Adam(self.dtd_head.parameters(), lr=0.01)
        self.dtd_head.train()
        for _ in range(15):
            optimizer.zero_grad()
            nn.MSELoss()(self.dtd_head(X), y).backward()
            optimizer.step()
        self.dtd_head.eval()

        explanations = []
        for vec, token_emb, offsets, raw_text in data_list:
            vec_tensor = vec.float().detach().clone().requires_grad_(True)
            score = self.dtd_head(vec_tensor)
            r_input = self.dtd_backprop_logic(vec_tensor, score)
            relevance = torch.matmul(token_emb.float().squeeze(0), r_input.flatten()).cpu().detach().numpy()
            norm_rel = (relevance - relevance.min()) / (relevance.max() - relevance.min() + 1e-9)

            words = pythai_word_tokenize(raw_text, engine='newmm')
            word_spans, curr = [], 0
            for w in words:
                w_s = w.strip()
                if not w_s: curr += len(w); continue
                start = raw_text.find(w_s, curr)
                if start == -1: start = curr
                word_spans.append({'word': w_s, 'start': start, 'end': start + len(w_s), 'scores': []})
                curr = start + len(w_s)

            for i, (os, oe) in enumerate(offsets):
                if os == oe: continue
                for span in word_spans:
                    if not (oe <= span['start'] or os >= span['end']):
                        span['scores'].append(norm_rel[i])

            expl = [{"token": s['word'], "relevance_score": float(np.median(s['scores']))} for s in word_spans if s['scores'] and len(s['word']) > 1]
            explanations.append(sorted(expl, key=lambda x: x['relevance_score'], reverse=True))
        return explanations