import json
import requests
from tqdm import tqdm

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b" # หรือโมเดลอื่นที่คุณใช้งาน

def generate_synthetic_queries(course_name, syllabus):
    prompt = f"""
    ในฐานะนักศึกษาที่กำลังหาข้อมูลลงทะเบียนเรียน
    จงอ่านรายละเอียดวิชาต่อไปนี้:
    ชื่อวิชา: {course_name}
    รายละเอียด: {syllabus[:1000]}
    
    คำสั่ง: แต่งคำค้นหาสั้นๆ (Query) ที่คิดว่านักศึกษาจะพิมพ์เพื่อค้นหาวิชานี้ มา 3 ประโยค
    (เช่น 'อยากเรียนเขียนโปรแกรม', 'วิชาที่สอนทำเว็บ', 'คณิตศาสตร์พื้นฐาน')
    ตอบมาเป็นข้อๆ 1. 2. 3. โดยไม่ต้องมีคำอธิบายเพิ่มเติม
    """
    
    try:
        response = requests.post(OLLAMA_URL, json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.7, "num_predict": 100}
        }, timeout=30)
        
        if response.status_code == 200:
            text = response.json().get('response', '')
            # ตัดแบ่งบรรทัดและลบตัวเลขด้านหน้าออก (เช่น "1. ", "2. ")
            queries = [line.split('.', 1)[-1].strip() for line in text.split('\n') if line.strip() and line[0].isdigit()]
            return [q for q in queries if q] # กรองค่าว่าง
        return []
    except Exception as e:
        print(f"Error generating queries for {course_name}: {e}")
        return []

def create_training_dataset(input_json, output_json):
    print(f"[INFO] Reading {input_json}...")
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    training_pairs = []
    
    print("[INFO] Generating synthetic queries via LLM...")
    for course in tqdm(data):
        course_name = course.get('symbolic_data', {}).get('course_name_th', '')
        syllabus = course.get('neural_data', {}).get('cleaned_syllabus_text', '')
        
        if not course_name or not syllabus:
            continue
            
        # 1. คู่เบสิค: ชื่อวิชา -> Syllabus
        training_pairs.append({
            "query": course_name,
            "document": syllabus
        })
        
        # 2. คู่ขั้นสูง: LLM Synthetic Queries -> Syllabus
        synthetic_queries = generate_synthetic_queries(course_name, syllabus)
        for q in synthetic_queries:
            training_pairs.append({
                "query": q,
                "document": syllabus
            })
            
    print(f"[INFO] Saving {len(training_pairs)} training pairs to {output_json}...")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(training_pairs, f, ensure_ascii=False, indent=2)
    print("[SUCCESS] Dataset creation complete.")

if __name__ == "__main__":
    # ต้องมีไฟล์ final_neuro_symbolic_data.json อยู่ในโฟลเดอร์เดียวกัน
    create_training_dataset('final_neuro_symbolic_data.json', 'wangchan_training_data.json')