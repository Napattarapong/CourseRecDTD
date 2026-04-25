import json
import os

def display_cleaned_courses(file_path):
    if not os.path.exists(file_path):
        print(f"Error: Cannot find '{file_path}'")
        return

    # กำหนด Output Path ตามที่คุณต้องการ
    output_directory = r'C:\Users\Napattarapong\Desktop\sci_data'
    output_file = os.path.join(output_directory, 'cleaned_neuro_symbolic_data.json')

    # ตรวจสอบว่ามีโฟลเดอร์อยู่จริงไหม ถ้าไม่มีให้สร้าง (ป้องกัน Error)
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Keywords ที่ต้องการตัดออกทั้งหมด (รวม SPC TOP และ SPEC TOP)
        exclude_keywords = [
            'SEMINAR', 'THESIS', 'DISSERTATION', 
            'ADV TOPIC', 'ADVANCED TOPIC', 'COMPUTIN',
            'SPEC TOP', 'SPC TOP', 'SPECIAL TOPIC', 'SPECIAL TOPICS'
        ]

        seen_ids = set()
        cleaned_list = []

        for item in data:
            sym = item.get('symbolic_data', {})
            c_id = sym.get('course_id', '').strip()
            
            if c_id in seen_ids or not c_id:
                continue
            
            name_en = sym.get('course_name_en', '').upper()
            name_th = sym.get('course_name_th', '').upper()

            is_excluded = any(key in name_en or key in name_th for key in exclude_keywords)
            
            if not is_excluded:
                seen_ids.add(c_id)
                cleaned_list.append(item)

        # ส่วนการแสดงผลตาราง
        id_w, name_w, level_w = 10, 50, 20
        header = f"{'ID':<{id_w}} | {'Course Name (English Focus)':<{name_w}} | {'Level':<{level_w}}"
        sep = "-" * (id_w + name_w + level_w + 6)
        
        print("\n" + sep)
        print(header)
        print(sep)

        for item in cleaned_list:
            sym = item.get('symbolic_data', {})
            c_id = sym.get('course_id', "N/A")
            c_name = sym.get('course_name_en') or sym.get('course_name_th') or "Unknown"
            c_level = sym.get('degree_level', "N/A")
            display_name = (c_name[:name_w-3] + "...") if len(c_name) > name_w else c_name
            print(f"{c_id:<{id_w}} | {display_name:<{name_w}} | {c_level:<{level_w}}")

        print(sep)
        print(f"Original: {len(data)} | Cleaned: {len(cleaned_list)} | Removed: {len(data) - len(cleaned_list)}")
        print(sep)

        # บันทึกลงใน Path ที่กำหนด
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(cleaned_list, f, ensure_ascii=False, indent=4)
        print(f"[INFO] Data cleanup complete.")
        print(f"[INFO] File saved to: {output_file}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # ต้องมั่นใจว่าไฟล์ต้นฉบับอยู่ในที่เดียวกับสคริปต์นี้
    display_cleaned_courses('final_neuro_symbolic_data.json')