import json
import faiss
import numpy as np
import torch
from tqdm import tqdm

def build_index(model_type):
    if model_type == 'bge':
        from engine import ExplainableCourseAdvisor
        output_filename = 'perfect_course_vectors.index'
        dimension = 1024
        print("\n[INFO] Building FAISS Index for BGE-M3 (1024 dims)")
    elif model_type == 'wangchan':
        from engine_wangchan import ExplainableCourseAdvisor
        output_filename = 'wangchan_course_vectors.index'
        dimension = 768
        print("\n[INFO] Building FAISS Index for Tuned WangchanBERTa (768 dims)")
    else:
        return

    advisor = ExplainableCourseAdvisor()
    
    with open('final_neuro_symbolic_data.json', 'r', encoding='utf-8') as f:
        courses = json.load(f)

    index = faiss.IndexFlatL2(dimension)
    vectors = []

    for course in tqdm(courses):
        text = course.get('neural_data', {}).get('cleaned_syllabus_text', '')
        if not text.strip(): text = course.get('symbolic_data', {}).get('course_name_th', '')
        
        vec, _, _, _ = advisor.get_internal_states(text)
        vectors.append(vec.cpu().detach().numpy().astype(np.float32).flatten())

    vector_matrix = np.array(vectors)
    index.add(vector_matrix)
    faiss.write_index(index, output_filename)
    print(f"[SUCCESS] Saved to {output_filename}")

if __name__ == "__main__":
    print("Select model to build index:")
    print("1. BGE-M3")
    print("2. Fine-Tuned WangchanBERTa")
    print("3. Build Both")
    
    choice = input("Enter choice (1/2/3): ")
    if choice == '1': build_index('bge')
    elif choice == '2': build_index('wangchan')
    elif choice == '3':
        build_index('bge')
        build_index('wangchan')
    else:
        print("Invalid choice. Exiting.")