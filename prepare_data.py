import pandas as pd
import re
import json

def clean_and_transform_data(raw_csv_path, output_json_path):
    print(f"Loading data from: {raw_csv_path}...")
    
    try:
        df = pd.read_csv(raw_csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(raw_csv_path, encoding='tis-620')
        
    cleaned_dataset = []
    
    for index, row in df.iterrows():
        course_id = str(row['รหัสวิชา']).strip()
        course_name_en = str(row['ชื่อ ENG']).strip() if pd.notna(row['ชื่อ ENG']) else ""
        course_name_th = str(row['ชื่อไทย']).strip() if pd.notna(row['ชื่อไทย']) else ""
        degree_level = str(row['ระดับ']).strip() if pd.notna(row['ระดับ']) else ""
        raw_syllabus = str(row['Syllabus']) if pd.notna(row['Syllabus']) else ""
        
        split_parts = re.split(r'###\s*\*\*3\.', raw_syllabus)
        useful_text = split_parts[0] 
        
        clean_text = re.sub(r'[*#>\-]', '', useful_text) 
        clean_text = re.sub(r'\n+', ' ', clean_text)     
        clean_text = re.sub(r'\s+', ' ', clean_text)     
        clean_text = clean_text.strip()
        
        course_json = {
            "symbolic_data": {
                "course_id": course_id,
                "course_name_en": course_name_en,
                "course_name_th": course_name_th,
                "degree_level": degree_level,
                "prerequisites": []
            },
            "neural_data": {
                "cleaned_syllabus_text": clean_text
            }
        }
        cleaned_dataset.append(course_json)
        
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned_dataset, f, indent=2, ensure_ascii=False)
        
    print(f"Data cleaning completed. Processed {len(cleaned_dataset)} courses.")
    print(f"Output saved to: {output_json_path}")

if __name__ == "__main__":
    INPUT_CSV = '2301_courses_syllabus.csv'       
    OUTPUT_JSON = 'syllabus_cleaned.json' 
    
    clean_and_transform_data(INPUT_CSV, OUTPUT_JSON)