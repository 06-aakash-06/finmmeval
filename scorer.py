import json
import os
from rouge_score import rouge_scorer

GROUND_TRUTH_FILE = "dataset/polyfiqa_easy.json"
PREDICTION_FILE = "submission_easy_rag.jsonl"

def calculate_score():
    if not os.path.exists(PREDICTION_FILE):
        print(f"[ERROR] Could not find {PREDICTION_FILE}")
        return

    ground_truths = []
    with open(GROUND_TRUTH_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ground_truths.append(json.loads(line)["answer"])

    predictions = []
    with open(PREDICTION_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                predictions.append(json.loads(line)["answer"])

    print("\nCalculating Official ROUGE-1 Metric & Analyzing Errors...")
    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
    
    total_f1, total_p, total_r = 0, 0, 0
    count = min(len(ground_truths), len(predictions))
    
    # Store individual scores for analysis
    results_log = []

    for idx, (ref_ans, pred_ans) in enumerate(zip(ground_truths, predictions)):
        scores = scorer.score(ref_ans, pred_ans)
        f1 = scores['rouge1'].fmeasure
        
        total_f1 += f1
        total_p += scores['rouge1'].precision
        total_r += scores['rouge1'].recall
        
        results_log.append({
            "index": idx + 1,
            "f1": f1,
            "truth": ref_ans,
            "pred": pred_ans
        })

    avg_p = (total_p / count) * 100
    avg_r = (total_r / count) * 100
    avg_f1 = (total_f1 / count) * 100

    print("="*50)
    print(f"📊 CLEF POLYFIQA EVALUATION REPORT 📊")
    print("="*50)
    print(f"Questions Evaluated: {count} / 76")
    print(f"ROUGE-1 Precision:   {avg_p:.2f}%")
    print(f"ROUGE-1 Recall:      {avg_r:.2f}%")
    print(f"ROUGE-1 F1-Score:    {avg_f1:.2f}%")
    print("="*50)
    
    # Print the 3 WORST answers to diagnose the problem
    print("\n🚨 ERROR ANALYSIS: TOP 3 WORST PREDICTIONS 🚨")
    print("Comparing your worst answers to find formatting/retrieval bugs...\n")
    
    # Sort by F1 score ascending (lowest first)
    results_log.sort(key=lambda x: x["f1"])
    
    for i in range(3):
        item = results_log[i]
        print(f"--- FAILED QUESTION #{item['index']} (F1: {item['f1']*100:.2f}%) ---")
        print(f"GROUND TRUTH:\n{item['truth']}\n")
        print(f"GROQ PREDICTION:\n{item['pred']}\n")
        print("-" * 50)

if __name__ == "__main__":
    calculate_score()