import re
import json
from openai import OpenAI
from pydantic import BaseModel
from typing import List, Union

client = OpenAI(
    api_key="YOUR_TYPHOON_API_KEY",
    base_url="https://api.opentyphoon.ai/v1"
)

# โครงสร้างสำหรับเก็บ Logic ที่ซับซ้อน
class PrereqLogic(BaseModel):
    logic_type: str # 'SIMPLE', 'AND', 'OR'
    courses: List[str]

def extract_complex_logic(txt_path, json_path, output_path):
    with open(txt_path, 'r', encoding='utf-8') as f:
        content = f.read()

    sections = content.split('--------------------------------------------------------------------------------')
    
    # 1. Regex ดึงข้อความดิบออกมาก่อน
    raw_logic_map = {}
    for section in sections:
        main_id_match = re.search(r'\d+\s+(\d{7})', section)
        if main_id_match:
            mid = main_id_match.group(1)
            # ดึงข้อความทั้งหมดหลัง 'เงื่อนไขรายวิชา :' จนจบหลักหน่วยของรหัสวิชาหรือขึ้นบรรทัดใหม่
            logic_text = re.search(r'เงื่อนไขรายวิชา\s+:\s*(.*)', section)
            if logic_text:
                raw_logic_map[mid] = logic_text.group(1).strip()

    # 2. ใช้ LLM แปลงข้อความดิบเป็นตรรกะ
    with open(json_path, 'r', encoding='utf-8') as f:
        master_data = json.load(f)

    for item in master_data:
        cid = item['symbolic_data']['course_id']
        if cid in raw_logic_map and raw_logic_map[cid]:
            raw_text = raw_logic_map[cid]
            
            # ถ้ามีแค่รหัสเดียว ไม่ต้องส่งหา LLM เพื่อประหยัด (Option)
            # แต่ถ้ามีคำว่า 'หรือ', 'และ', 'OR', 'AND' ให้ส่งหา LLM
            if any(k in raw_text for k in ['หรือ', 'และ', 'OR', 'AND', '/', ',']):
                prompt = f"แปลงเงื่อนไขรายวิชานี้เป็น JSON: '{raw_text}' ให้สกัดเฉพาะรหัสวิชา 7 หลัก"
                
                try:
                    response = client.beta.chat.completions.parse(
                        model="typhoon-v1.5-flash",
                        messages=[
                            {"role": "system", "content": "คุณคือตัวแปลงตรรกะวิชาบังคับก่อน ตอบในรูปแบบ JSON: {'logic': 'AND/OR/SINGLE', 'codes': ['รหัสวิชา']}"},
                            {"role": "user", "content": prompt}
                        ],
                        response_format=PrereqLogic, # ใช้ Pydantic คุม
                    )
                    logic_data = response.choices[0].message.parsed
                    # บันทึกลง JSON (ในอนาคต Symbolic Engine จะได้อ่าน Logic นี้ออก)
                    item['symbolic_data']['prerequisites'] = logic_data.courses
                    item['symbolic_data']['prereq_logic'] = logic_data.logic_type
                except:
                    # Fallback ถ้า LLM พลาด
                    item['symbolic_data']['prerequisites'] = re.findall(r'\d{7}', raw_text)
            else:
                # กรณีมีรหัสเดียวเพียวๆ ใช้ Regex ปกติ
                item['symbolic_data']['prerequisites'] = re.findall(r'\d{7}', raw_text)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(master_data, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    extract_complex_logic('2301_courses.txt', 'syllabus_cleaned.json', 'final_complex_logic.json')