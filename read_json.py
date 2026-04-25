import json

def inspect_json_data(filepath):
    print(f"Loading JSON file: {filepath}...\n")
    
    with open(filepath, 'r', encoding='utf-8') as file:
        courses = json.load(file)
        
    total_courses = len(courses)
    print(f"Total courses loaded: {total_courses}")
    print("-" * 50)
    
    if total_courses == 0:
        print("Warning: JSON file is empty.")
        return

    print("Sample Data [Index 0]:")
    first_course = courses[0]
    print(json.dumps(first_course, indent=2, ensure_ascii=False))
    print("-" * 50)
    
    print("Extracting first 5 courses:")
    for i in range(min(5, total_courses)):
        course_id = courses[i]["symbolic_data"]["course_id"]
        course_name = courses[i]["symbolic_data"]["course_name_th"]
        syllabus_text = courses[i]["neural_data"]["cleaned_syllabus_text"]
        
        text_length = len(syllabus_text) 
        
        print(f"[{course_id}] {course_name} | Length of Syllabus: {text_length} chars")

if __name__ == "__main__":
    JSON_FILE_PATH = 'syllabus_cleaned.json' 
    inspect_json_data(JSON_FILE_PATH)