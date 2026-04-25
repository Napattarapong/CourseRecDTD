import re
import json
import os
from typing import List, Union, Optional
from pydantic import BaseModel
from openai import OpenAI

client = OpenAI(
    api_key="sk-ho9yhilhoRdtOsNQpiIye6XRqabmf9FjMvWJMgbhhnXOK1Ck",
    base_url="https://api.opentyphoon.ai/v1"
)

class PrereqNode(BaseModel):
    logic: str
    course_id: Optional[str] = None
    conditions: Optional[List['PrereqNode']] = None

PrereqNode.update_forward_refs()

def extract_raw_sections(txt_path):
    with open(txt_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    sections = content.split('-' * 80)
    raw_map = {}
    
    for section in sections:
        id_match = re.search(r'\d+\s+(\d{7})', section)
        if id_match:
            cid = id_match.group(1)
            logic_text = re.search(r'เงื่อนไขรายวิชา\s+:\s*(.*)', section)
            if logic_text:
                clean_text = logic_text.group(1).strip()
                if clean_text and not any(x in clean_text for x in ["-", "ไม่มี"]):
                    raw_map[cid] = clean_text
    return raw_map

def parse_logic_with_llm(raw_text):
    prompt = f"""
    Parse the following university prerequisite text into a structured JSON tree.
    Text: "{raw_text}"

    Rules:
    1. Use 'SINGLE' for individual course codes.
    2. Use 'AND' or 'OR' for logical connections.
    3. Maintain nested parentheses structure.
    4. Ensure all course codes are 7-digit strings.

    Example Input: "2301234 AND (2301265 OR 2301365)"
    Example Output:
    {{
      "logic": "AND",
      "conditions": [
        {{ "logic": "SINGLE", "course_id": "2301234" }},
        {{
          "logic": "OR",
          "conditions": [
            {{ "logic": "SINGLE", "course_id": "2301265" }},
            {{ "logic": "SINGLE", "course_id": "2301365" }}
          ]
        }}
      ]
    }}
    """

    try:
        response = client.beta.chat.completions.parse(
            model="typhoon-v2.5-30b-a3b-instruct",
            messages=[
                {"role": "system", "content": "You are a specialized logic parser that outputs strictly structured JSON."},
                {"role": "user", "content": prompt}
            ],
            response_format=PrereqNode,
            temperature=0
        )
        return response.choices[0].message.parsed.dict(exclude_none=True)
    except Exception as e:
        print(f"[ERROR] LLM Parsing failed: {e}")
        return None

def main():
    TXT_FILE = '2301_courses.txt'
    JSON_FILE = 'syllabus_cleaned.json'
    OUTPUT_FILE = 'final_neuro_symbolic_data.json'

    raw_data = extract_raw_sections(TXT_FILE)
    
    with open(JSON_FILE, 'r', encoding='utf-8') as f:
        master_data = json.load(f)

    for item in master_data:
        cid = item['symbolic_data']['course_id']
        if cid in raw_data:
            print(f"[PROCESS] Parsing logic for {cid}...")
            parsed_logic = parse_logic_with_llm(raw_data[cid])
            if parsed_logic:
                item['symbolic_data']['prerequisites'] = parsed_logic
            else:
                item['symbolic_data']['prerequisites'] = {"logic": "NONE", "conditions": []}
        else:
            item['symbolic_data']['prerequisites'] = {"logic": "NONE", "conditions": []}

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(master_data, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()