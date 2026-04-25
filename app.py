from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List
from contextlib import asynccontextmanager
import json, os, faiss, numpy as np, traceback

from engine import ExplainableCourseAdvisor as AdvisorBGE, QueryExpander
from main import TechnicalPreprocessor

class Highlight(BaseModel):
    token: str
    relevance_score: float

class CourseResult(BaseModel):
    course_id: str
    course_name_en: str 
    degree_level: str
    similarity_score: float
    prerequisites: str
    highlights: List[Highlight]
    syllabus_text: str

class SearchRequest(BaseModel):
    query: str

class SearchResponse(BaseModel):
    extracted_concepts: str
    results: List[CourseResult]

advisor, expander, preprocessor, faiss_idx, db = [None]*5

@asynccontextmanager
async def lifespan(app: FastAPI):
    global advisor, expander, preprocessor, faiss_idx, db
    try:
        data_path = r'C:\Users\Napattarapong\Desktop\sci_data\cleaned_neuro_symbolic_data.json'
        
        if not os.path.exists(data_path):
            data_path = 'final_neuro_symbolic_data.json'

        with open(data_path, 'r', encoding='utf-8') as f: 
            db = json.load(f)
        
        faiss_idx = faiss.read_index('perfect_course_vectors.index')
        
        all_raw = [c.get('neural_data', {}).get('cleaned_syllabus_text', '') for c in db]
        preprocessor = TechnicalPreprocessor(all_raw)
        advisor = AdvisorBGE()
        expander = QueryExpander()
        
        print(f"[INFO] System Ready. Data loaded from: {data_path}")
    except: 
        traceback.print_exc()
    yield

app = FastAPI(title="Academic Discovery", lifespan=lifespan)

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Course Discovery Engine</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Sarabun:wght@400;500;600&display=swap" rel="stylesheet">
        <style>
            :root { --accent: #2563eb; --bg: #f8fafc; --text: #0f172a; --border: #e2e8f0; }
            body { font-family: 'Inter', 'Sarabun', sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 40px; }
            .container { max-width: 900px; margin: auto; }
            
            .control-panel { background: #fff; padding: 25px; border-radius: 16px; border: 1px solid var(--border); box-shadow: 0 4px 12px rgba(0,0,0,0.03); margin-bottom: 30px; }
            .search-bar { display: flex; gap: 10px; margin-bottom: 20px; }
            input { flex: 1; padding: 14px 20px; border: 1px solid var(--border); border-radius: 10px; font-size: 16px; outline: none; }
            button { background: var(--accent); color: white; border: none; padding: 12px 30px; border-radius: 10px; cursor: pointer; font-weight: 600; }
            
            .filter-group { display: flex; gap: 20px; align-items: center; font-size: 0.9em; color: #64748b; padding-left: 5px; }
            .filter-group label { display: flex; align-items: center; gap: 8px; cursor: pointer; }

            .pill-container { display: none; margin: 25px 0; padding: 18px; background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 12px; }
            .pill-label { font-size: 0.75em; text-transform: uppercase; color: var(--accent); font-weight: 600; margin-bottom: 5px; display: block; }

            .course-card { background: #fff; border-radius: 20px; padding: 35px; margin-bottom: 25px; border: 1px solid var(--border); transition: transform 0.2s; }
            .course-id { color: var(--accent); font-weight: 600; font-size: 0.9em; }
            .course-name { font-size: 1.4em; font-weight: 600; margin: 5px 0 15px 0; display: block; color: #1e293b; }
            
            .reasoning-box { background: #f8fafc; padding: 20px; border-radius: 12px; margin: 15px 0; border-left: 5px solid var(--accent); font-size: 0.95em; color: #475569; }
            .meta-data { font-size: 0.85em; color: #94a3b8; display: flex; gap: 25px; border-top: 1px solid #f1f5f9; padding-top: 20px; margin-top: 20px; }
            
            .tag { display: inline-block; background: #fff; border: 1px solid var(--border); padding: 5px 12px; border-radius: 8px; margin: 4px; font-size: 0.8em; }
            .tag b { color: var(--accent); margin-left: 6px; }
            
            .loader { display: none; text-align: center; padding: 40px; color: var(--accent); font-weight: 600; }
            
            .read-more-btn { color: var(--accent); background: none; border: none; padding: 0; font-size: 0.9em; font-weight: 600; cursor: pointer; margin-top: 8px; text-decoration: underline; }
            .syllabus-content { color: #334155; display: inline-block; margin-top: 5px; white-space: pre-wrap; line-height: 1.5; }
        </style>
    </head>
    <body>
        <div class="container">
            <header style="text-align:center; margin-bottom:40px;">
                <h1 style="margin:0;">Academic Discovery</h1>
                <p style="color:#64748b;">Neuro-Symbolic Relationship Analysis</p>
            </header>
            
            <div class="control-panel">
                <div class="search-bar">
                    <input type="text" id="query" placeholder="e.g. Machine Learning, Statistics...">
                    <button onclick="search()">Search</button>
                </div>
                <div class="filter-group">
                    <span>Degree Level:</span>
                    <label><input type="radio" name="level" value="all" checked onchange="renderResults()"> All Levels</label>
                    <label><input type="radio" name="level" value="undergrad" onchange="renderResults()"> Undergraduate</label>
                    <label><input type="radio" name="level" value="grad" onchange="renderResults()"> Graduate</label>
                </div>
            </div>

            <div id="loader" class="loader">Analyzing Knowledge Graph and Syllabus Data...</div>
            
            <div id="expansion_pill" class="pill-container">
                <span class="pill-label">Technical Query Expansion</span>
                <span id="exp_text" style="color: #1e40af; font-weight:500;"></span>
            </div>

            <div id="results"></div>
        </div>

        <script>
            let globalCourseResults = [];

            async function search() {
                const q = document.getElementById('query').value;
                if(!q) return;

                const out = document.getElementById('results');
                const pill = document.getElementById('expansion_pill');
                const expT = document.getElementById('exp_text');
                const load = document.getElementById('loader');

                out.innerHTML = ''; pill.style.display = 'none'; load.style.display = 'block';

                try {
                    const r = await fetch('/search', { 
                        method: 'POST', 
                        headers: {'Content-Type': 'application/json'}, 
                        body: JSON.stringify({query: q}) 
                    });
                    const d = await r.json();
                    load.style.display = 'none';
                    
                    if (d.results.length === 0) {
                        out.innerHTML = '<p style="text-align:center; color:#94a3b8; margin-top:40px;">No records found.</p>';
                        return;
                    }

                    expT.innerText = d.extracted_concepts; 
                    pill.style.display = 'block';
                    
                    globalCourseResults = d.results;
                    renderResults();
                } catch (e) { 
                    load.style.display='none'; 
                    alert('Error: System offline or connection failed.'); 
                }
            }

            function renderResults() {
                const levelFilter = document.querySelector('input[name="level"]:checked').value;
                const out = document.getElementById('results');
                let filteredData = globalCourseResults;

                if (levelFilter === 'undergrad') {
                    filteredData = globalCourseResults.filter(c => c.degree_level.includes('ปริญญาตรี'));
                } else if (levelFilter === 'grad') {
                    filteredData = globalCourseResults.filter(c => c.degree_level.includes('บัณฑิตศึกษา'));
                }

                if (filteredData.length === 0) {
                    out.innerHTML = '<p style="text-align:center; color:#94a3b8; margin-top:40px;">No courses match the selected degree level.</p>';
                    return;
                }

                out.innerHTML = filteredData.map((c, index) => {
                    const isLong = c.syllabus_text.length > 300;
                    const shortText = isLong ? c.syllabus_text.substring(0, 300) + '...' : c.syllabus_text;
                    
                    return `
                    <div class="course-card">
                        <div class="course-id">${c.course_id}</div>
                        <b class="course-name">${c.course_name_en}</b>
                        <div class="reasoning-box">
                            <strong style="color:var(--accent); font-size:0.9em; text-transform:uppercase;">COURSE SYLLABUS</strong><br>
                            <span class="syllabus-content" id="syl-short-${index}">${shortText}</span>
                            <span class="syllabus-content" id="syl-full-${index}" style="display:none;">${c.syllabus_text}</span>
                            ${isLong ? `<br><button class="read-more-btn" id="syl-btn-${index}" onclick="toggleSyllabus(${index})">Read More</button>` : ''}
                        </div>
                        <div class="meta-data">
                            <span><b>Level:</b> ${c.degree_level}</span>
                            <span><b>Prerequisites:</b> ${c.prerequisites}</span>
                        </div>
                        <div style="margin-top:20px;">
                            <div style="font-size:0.7em; font-weight:600; color:#94a3b8; margin-bottom:8px; text-transform:uppercase;">Evidence Tokens (DTD)</div>
                            ${c.highlights.map(h => `<span class="tag">${h.token}<b>${h.relevance_score.toFixed(3)}</b></span>`).join('')}
                        </div>
                    </div>`;
                }).join('');
            }

            function toggleSyllabus(index) {
                const shortText = document.getElementById(`syl-short-${index}`);
                const fullText = document.getElementById(`syl-full-${index}`);
                const btn = document.getElementById(`syl-btn-${index}`);

                if (shortText.style.display === 'none') {
                    shortText.style.display = 'inline-block';
                    fullText.style.display = 'none';
                    btn.innerText = 'Read More';
                } else {
                    shortText.style.display = 'none';
                    fullText.style.display = 'inline-block';
                    btn.innerText = 'Read Less';
                }
            }
        </script>
    </body>
    </html>
    """

@app.post("/search", response_model=SearchResponse)
async def search_courses(item: SearchRequest):
    try:
        concepts = expander.expand(item.query)
        search_str = f"{item.query} {concepts}"
        
        clean_q = preprocessor.clean(search_str) or item.query
        v, _, _ = advisor.get_internal_states(clean_q)
        dist, idx = faiss_idx.search(v.cpu().detach().numpy().astype(np.float32), 8)
        
        candidate_indices = idx[0]
        candidate_distances = dist[0]
        
        res = []
        for idx_val, d_val in zip(candidate_indices, candidate_distances):
            if idx_val >= len(db): continue
            
            course_data = db[idx_val]
            sym = course_data.get('symbolic_data', {})
            deg = sym.get('degree_level', 'Unknown')
            c_name_en = sym.get('course_name_en') or sym.get('course_name_th', 'Unknown Course')
            
            syl_raw = course_data.get('neural_data', {}).get('cleaned_syllabus_text', 'No syllabus provided.')
            
            expl = advisor.generate_explanation(item.query, [course_data], [d_val])[0]
            
            res.append(CourseResult(
                course_id=sym.get('course_id', 'N/A'),
                course_name_en=c_name_en,
                degree_level=deg,
                similarity_score=float(d_val),
                prerequisites="Required",
                highlights=[Highlight(**h) for h in expl],
                syllabus_text=syl_raw
            ))
            
        return SearchResponse(extracted_concepts=concepts, results=res)
    except: 
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal analysis error")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)