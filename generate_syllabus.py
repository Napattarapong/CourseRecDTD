from openai import OpenAI
import csv
import time
import re

# ==== Config ====
API_KEY = "sk-ho9yhilhoRdtOsNQpiIye6XRqabmf9FjMvWJMgbhhnXOK1Ck"  # Typhoon API Key ของคุณ
INPUT_FILE = "2301_courses.txt"  # ไฟล์รายวิชา
OUTPUT_FILE = "2301_courses_syllabus.csv"  # CSV เก็บผลลัพธ์
DELAY_SEC = 10  # delay ปลอดภัยระหว่าง request

# ==== Initialize Typhoon client ====
client = OpenAI(api_key=API_KEY, base_url="https://api.opentyphoon.ai/v1")

# ==== Helper functions ====
def is_course_start(line):
    return re.match(r"^\s*\d+\s+23\d{5}", line)

def extract_course_info(block):
    first_line = block[0]
    m = re.search(r"(\d{7})\s+(.+?)\s{2,}", first_line)
    code = m.group(1).strip() if m else ""
    name_eng = m.group(2).strip() if m else ""
    name_th = ""
    level = ""
    for line in block[1:]:
        if "(ไทย)" in line:
            name_th = line.split(":")[-1].strip()
        elif "ระดับการศึกษา" in line:
            level = line.split(":")[-1].strip()
    return code, name_eng, name_th, level

def generate_syllabus(course_name):
    prompt = f"""
คุณเป็นอาจารย์ผู้เชี่ยวชาญด้านการสร้าง syllabus ภาษาไทย

สร้าง **syllabus ภาษาไทย** สำหรับวิชา '{course_name}' ให้ประกอบด้วย:

1. หัวข้อหลักของรายวิชา (Topics / Modules)
2. Learning outcomes
3. ตารางการให้คะแนนหรือประเมินผล (Grading scheme)

**ข้อสำคัญ:**
- ไม่ต้องใส่ชื่ออาจารย์
- ไม่ต้องใส่ เวลาเรียน, ห้องเรียน, รหัสวิชา, ภาคการศึกษา
- แค่เนื้อหาวิชาและวิธีประเมินผล
- Generate ภาษาไทยตามความเหมาะสมของวิชา
"""
    try:
        stream = client.chat.completions.create(
            model="typhoon-v2.5-30b-a3b-instruct",
            messages=[
                {"role": "system", "content": "คุณเป็นอาจารย์มหาวิทยาลัยผู้เชี่ยวชาญในการสร้าง syllabus ภาษาไทย"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.6,
            top_p=0.7,
            frequency_penalty=0,
            stream=True,
            max_completion_tokens=4000
        )
        result = ""
        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                delta = chunk.choices[0].delta.content
                print(delta, end="", flush=True)
                result += delta
        print("\n" + "-"*50 + "\n")
        return result
    except Exception as e:
        print(f"Error generating syllabus for {course_name}: {e}")
        return "Error generating syllabus"

# ==== อ่านไฟล์ + แยก block ของแต่ละวิชา ====
courses_blocks = []
current_block = []

with open(INPUT_FILE, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if is_course_start(line):
            if current_block:
                courses_blocks.append(current_block)
            current_block = [line]
        else:
            if current_block:
                current_block.append(line)
    if current_block:
        courses_blocks.append(current_block)

# ==== Generate syllabus + save CSV แบบ dynamic + slow-safe ====
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["รหัสวิชา", "ชื่อ ENG", "ชื่อไทย", "ระดับ", "Syllabus"])

    for i, block in enumerate(courses_blocks, 1):
        code, name_eng, name_th, level = extract_course_info(block)
        print(f"[{i}/{len(courses_blocks)}] Generating syllabus for {name_eng} ...")
        syllabus = generate_syllabus(name_eng)
        writer.writerow([code, name_eng, name_th, level, syllabus])
        time.sleep(DELAY_SEC)  # delay ปลอดภัยสำหรับ Typhoon API

print(f"Finished generating syllabus for {len(courses_blocks)} courses. Saved to {OUTPUT_FILE}")