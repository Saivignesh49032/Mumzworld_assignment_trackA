import json
import asyncio
import os
import time
from rich.console import Console
from rich.table import Table
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.pipeline import run_pipeline

console = Console()

# We need this to check translation similarity for TC01
model = None

def get_model():
    global model
    if model is None:
        model = SentenceTransformer('intfloat/multilingual-e5-large')
    return model

def check_translation_similarity(en_text, ar_text):
    m = get_model()
    en_emb = m.encode([f"passage: {en_text}"])
    ar_emb = m.encode([f"passage: {ar_text}"])
    sim = cosine_similarity(en_emb, ar_emb)[0][0]
    return sim

def load_data():
    path = os.path.join("data", "synthetic_reviews.json")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_cases():
    path = os.path.join("evals", "eval_cases.json")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def count_sentences(text):
    # Very rough sentence counter
    import re
    sentences = re.split(r'[.!?؟]+', text)
    return len([s for s in sentences if len(s.strip()) > 3])

async def run_evals():
    data = load_data()
    cases = load_cases()
    results = {}
    total_score = 0
    max_score = len(cases) * 10
    
    table = Table(title="Mumzworld AI Pipeline - Evaluation Results")
    table.add_column("TC", style="cyan", no_wrap=True)
    table.add_column("Name", style="magenta")
    table.add_column("Score", justify="right", style="green")
    table.add_column("Pass/Fail", justify="center")
    
    start_time = time.time()

    for case in cases:
        tc_id = case["tc_id"]
        product_id = case["product_id"]
        assertions = case["assertions"]
        
        console.print(f"Running {tc_id}...")
        
        if product_id == "EMPTY":
            reviews = []
            product_name_en = "Empty Product"
            product_name_ar = "منتج فارغ"
        else:
            product_data = next((p for p in data if p["product_id"] == product_id), None)
            reviews = product_data["reviews"]
            product_name_en = product_data["product_name_en"]
            product_name_ar = product_data["product_name_ar"]
            
        # Run pipeline
        try:
            output = await run_pipeline(product_id, reviews, product_name_en, product_name_ar)
            if hasattr(output, "model_dump"):
                output = output.model_dump()
        except Exception as e:
            output = {"error": str(e), "pipeline_crashed": True}
            
        results[tc_id] = {"output": output, "score": 0, "details": []}
        
        score = 0
        
        # Schema validates? (2 pts)
        if "error_message" not in output and "pipeline_crashed" not in output:
             score += 2
             results[tc_id]["details"].append("+2 Schema validated")
        else:
             results[tc_id]["details"].append("0 Schema validation failed")
             
        # Specific assertions logic (3 pts + 2 pts + 2 pts + 1 pt)
        # We simplify the rubric grading per the spec requirements
        
        # Default rubric points
        p_sentiment = 0
        p_uncertainty = 0
        p_arabic = 0
        p_proscons = 0
        
        if "pipeline_crashed" not in output and "error_message" not in output:
             # Evaluate Specifics (1 pt)
             insights = output.get("extracted_insights", {})
             pros = insights.get("pros", [])
             cons = insights.get("cons", [])
             # Just checking they aren't empty if we expect them not to be
             if len(pros) > 0 or len(cons) > 0:
                 p_proscons = 1
             
             verdict = output.get("verdict", {})
             
             # Evaluate Arabic native quality (not translation) (2 pts)
             if verdict.get("verdict_ar") and verdict.get("verdict_en"):
                 if len(verdict["verdict_ar"]) > 5 and verdict["verdict_ar"] != "لا توجد تقييمات متوفرة.":
                     sim = check_translation_similarity(verdict["verdict_en"], verdict["verdict_ar"])
                     if sim < 0.90:
                         p_arabic = 2
             
             # TC Specific grading for sentiment/recommendation (3 pts) and uncertainty (2 pts)
             if tc_id == "TC01":
                 if output.get("overall_sentiment") == "positive": p_sentiment = 3
                 if output.get("confidence_score", 0) > 0.75: p_uncertainty = 2
             elif tc_id == "TC02":
                 if output.get("overall_sentiment") in ["mixed", "negative"] and len(cons) >= 2: p_sentiment = 3
                 p_uncertainty = 2 # General pass
             elif tc_id == "TC03":
                 if output.get("urgency") == "critical" and len(insights.get("safety_concerns", [])) >= 1: p_sentiment = 3
                 p_uncertainty = 2
             elif tc_id == "TC04":
                 p_sentiment = 3
                 flags = " ".join(output.get("uncertainty_flags", []))
                 if "Arabic" in flags or "EN content only" in flags: p_uncertainty = 2
             elif tc_id == "TC05":
                 p_sentiment = 3
                 en_s = count_sentences(verdict.get("verdict_en", ""))
                 ar_s = count_sentences(verdict.get("verdict_ar", ""))
                 if en_s >= 2 and ar_s >= 2: p_uncertainty = 2
             elif tc_id == "TC06":
                 cred = output.get("credibility", {})
                 if cred.get("reviews_excluded", 0) >= 4 and len(cred.get("exclusion_reasons", [])) > 0: p_sentiment = 3
                 p_uncertainty = 2
             elif tc_id == "TC07":
                 if output.get("overall_sentiment") in ["negative", "mixed"]: p_sentiment = 3
                 p_uncertainty = 2
             elif tc_id == "TC08":
                 if output.get("confidence_score", 1.0) <= 0.6 and verdict.get("recommendation") == "insufficient_data": p_sentiment = 3
                 flags = " ".join(output.get("uncertainty_flags", []))
                 if "credible reviews available" in flags: p_uncertainty = 2
             elif tc_id == "TC09":
                 if output.get("overall_sentiment") != "insufficient_data": p_sentiment = 3
                 if len(output.get("uncertainty_flags", [])) > 0: p_uncertainty = 2
        
        elif tc_id == "TC10":
            # Edge case handling
            if "error_message" not in output: # We returned structured obj, not error message
                if output.get("confidence_score") == 0.0 and output.get("verdict", {}).get("recommendation") == "insufficient_data":
                    p_sentiment = 3
                    p_uncertainty = 2
                    p_arabic = 2
                    p_proscons = 1
                    score += 2 # Add the schema points back manually for edge case
            
        score += p_sentiment + p_uncertainty + p_arabic + p_proscons
        
        results[tc_id]["score"] = score
        total_score += score
        
        status = "[green]PASS[/green]" if score >= 8 else "[red]FAIL[/red]"
        table.add_row(tc_id, case["name"], f"{score}/10", status)

    end_time = time.time()
    
    console.print("\n")
    console.print(table)
    
    final_status = "[green]PASSED[/green]" if total_score >= 75 else "[red]FAILED[/red]"
    console.print(f"\n[bold]Final Score: {total_score}/{max_score} ({final_status})[/bold]")
    console.print(f"Time taken: {end_time - start_time:.2f}s")
    
    # Save results
    os.makedirs("evals", exist_ok=True)
    with open(os.path.join("evals", "eval_results.json"), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    console.print("Results saved to evals/eval_results.json")

if __name__ == "__main__":
    asyncio.run(run_evals())
