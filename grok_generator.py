import json
import os
import requests
import time
import tiktoken
import re
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- CONFIGURATION ---
API_KEY = "YOUR GROQ API KEY"

INPUT_FILE = "dataset/polyfiqa_easy.json"  
OUTPUT_FILE = "submission_easy_rag.jsonl"
URL = "https://api.groq.com/openai/v1/chat/completions"

MODEL_NAME = "llama-3.1-8b-instant" 
MAX_WORKERS = 1  
MAX_RETRIES = 5  

HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {API_KEY}"
}

# UPDATED PROMPT: Removed forced prefixes, maximizing pure extraction
SYSTEM_PROMPT = """You are a highly precise financial extraction AI evaluated strictly on exact word overlap. 

CRITICAL EXTRACTION RULES:
1. PURE EXTRACTION: Answer the user's question directly using ONLY the exact words, numbers, and terminology from the provided context.
2. NO CHAT: Do not write "Here is the answer" or use conversational filler.
3. PRESERVE NUMBERS: Copy numerical figures exactly as they appear in the source ($4.2B must remain $4.2B).
4. MULTILINGUAL SUPPORT: If the answer requires a quote from a foreign language news article, extract the quote in its ORIGINAL language. Do not translate.
5. NO MARKDOWN: Output plain text only. No bold (**), no bullet points."""

print("Loading tokenizer...")
enc = tiktoken.get_encoding("cl100k_base")

def chunk_text(text, chunk_size=400, overlap=80):
    tokens = enc.encode(text)
    chunks = []
    for i in range(0, len(tokens), chunk_size - overlap):
        chunk_tokens = tokens[i:i + chunk_size]
        chunks.append(enc.decode(chunk_tokens))
    return chunks

def retrieve_top_chunks(raw_prompt, top_k=5):
    """SMART RAG: Guarantees the question at the end of the prompt is never cut off."""
    if len(raw_prompt) < 1500:
        return raw_prompt
        
    # The question is always at the bottom of the dataset's prompt
    question_block = raw_prompt[-1500:] 
    context_block = raw_prompt[:-1500]
    
    chunks = chunk_text(context_block)
    if not chunks: 
        return raw_prompt[-25000:] # Safe fallback keeping the end
        
    tokenized_chunks = [chunk.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    tokenized_query = question_block.lower().split()
    
    top_chunks = bm25.get_top_n(tokenized_query, chunks, n=top_k)
    focused_context = "\n\n...[text omitted]...\n\n".join(top_chunks)
    
    return f"CONTEXT:\n{focused_context}\n\nQUESTION AND INSTRUCTIONS:\n{question_block}"

def post_process_answer(answer_text):
    """PHASE 4: Cleans output to maximize ROUGE-1 Precision"""
    # 1. Strip common prefixes that dilute precision
    prefixes_to_remove = ["Answer:", "News Evidence:", "Based on the provided documents:", "According to the sources:"]
    for prefix in prefixes_to_remove:
        if answer_text.startswith(prefix):
            answer_text = answer_text[len(prefix):].strip()
            
    # 2. Clean whitespace (Replace all newlines with spaces)
    answer_text = re.sub(r'\s+', ' ', answer_text).strip()
    
    # 3. Aggressive Brevity (Enforce ~100 word limit)
    words = answer_text.split()
    if len(words) > 100:
        answer_text = " ".join(words[:100])
        
    return answer_text

def query_model_with_retry(raw_prompt, retries=MAX_RETRIES):
    focused_prompt = retrieve_top_chunks(raw_prompt)

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": focused_prompt}
        ],
        "temperature": 0.0,  
        "max_tokens": 150    
    }
    
    for attempt in range(retries):
        try:
            response = requests.post(URL, headers=HEADERS, json=payload, timeout=30)
            response.raise_for_status()
            time.sleep(1.5) 
            raw_answer = response.json()['choices'][0]['message']['content'].strip()
            
            # Apply Phase 4 Cleaning
            return post_process_answer(raw_answer)
            
        except requests.exceptions.RequestException:
            if attempt < retries - 1:
                time.sleep(5)
            else:
                return "None"

def process_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"[FATAL] Could not find {INPUT_FILE}.")
        return

    questions = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for q_id, line in enumerate(f):
            if line.strip():  
                data = json.loads(line)
                data['q_id'] = q_id
                questions.append(data)

    print(f"Loaded {len(questions)} questions. Initiating Rate-Limit Safe Pipeline...")
    
    results = []
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(query_model_with_retry, item.get("query", "")): item 
            for item in questions
        }
        
        for future in tqdm(as_completed(future_to_task), total=len(questions), desc="Generating via Groq"):
            item = future_to_task[future]
            try:
                answer = future.result()
            except Exception:
                answer = "None"
                
            results.append({
                "q_id": item['q_id'],
                "task_id": item['task_id'],
                "answer": answer
            })

    results.sort(key=lambda x: x['q_id'])

    print(f"\n[INFO] Saving leaderboard submission to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        for res in results:
            sub_line = {"task_id": res["task_id"], "answer": res["answer"]}
            out_f.write(json.dumps(sub_line, ensure_ascii=False) + "\n")

    print(f"[SUCCESS] Pipeline complete. Ready for submission.")

if __name__ == "__main__":
    process_dataset()