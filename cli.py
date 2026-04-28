import json
import asyncio
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint
import os

from src.pipeline import run_pipeline
from src.models import ReviewSynthesisOutput

app = typer.Typer(help="Mumzworld Multilingual Review Synthesis Engine")
console = Console()

def load_data() -> list[dict]:
    data_path = os.path.join(os.path.dirname(__file__), "data", "synthetic_reviews.json")
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        console.print(f"[red]Error: Data file not found at {data_path}[/red]")
        raise typer.Exit(code=1)

def print_pretty_output(output: dict):
    """Prints the output in the rich format specified in the prompt."""
    if "error_message" in output:
        console.print(Panel(f"[red]Error:[/red] {output['error_message']}", title=f"Pipeline Error - {output['product_id']}"))
        return

    # Check for empty output
    if output.get("confidence_score") == 0.0 and output.get("verdict", {}).get("recommendation") == "insufficient_data":
         console.print(Panel(f"[red]Insufficient Data for {output['product_id']}[/red]\n{output.get('uncertainty_flags', [''])[0]}", title="Error"))
         return

    v = output["verdict"]
    c = output["credibility"]
    i = output["extracted_insights"]
    
    # Recommendation Icon and Text
    rec_text = v["recommendation"].replace("_", " ").title()
    rec_line = f"{v['recommendation_icon']} {rec_text}"
    
    # Title
    title = f"🍼 {output['product_name_en']} — {output['product_id']}"
    
    # Confidence & Reviews
    stats_line = f"Confidence: {output['confidence_score']:.2f} | Reviews: {c['reviews_used_for_synthesis']}/{c['total_reviews_input']} credible"
    
    # Verdicts
    verdicts = f"EN: {v['verdict_en']}\nAR: {v['verdict_ar']}"
    
    # Insights
    pros = ", ".join(i["pros"]) if i["pros"] else "None"
    cons = ", ".join(i["cons"]) if i["cons"] else "None"
    safety = ", ".join(i["safety_concerns"]) if i["safety_concerns"] else "None"
    
    flags_list = output.get("uncertainty_flags", [])
    flags = "\n      ".join(flags_list) if flags_list else "None"
    
    content = f"""{rec_line}
{stats_line}
─────────────────────────────────────────────────────
{verdicts}
─────────────────────────────────────────────────────
Pros: {pros}
Cons: {cons}
Safety Concerns: {safety}
⚠️  Flags: {flags}"""

    panel = Panel(content, title=title, expand=False, width=80)
    console.print(panel)

@app.command()
def run(product_id: str = typer.Option(..., help="Product ID to process"), 
        output_format: str = typer.Option("pretty", "--output", help="Output format: pretty or json")):
    """Run the pipeline for a single product."""
    data = load_data()
    
    product_data = next((p for p in data if p["product_id"] == product_id), None)
    
    if not product_data:
        console.print(f"[red]Product {product_id} not found in data file.[/red]")
        raise typer.Exit(code=1)
        
    reviews = product_data.get("reviews", [])
    
    console.print(f"Processing {len(reviews)} reviews for {product_id}...")
    
    result = asyncio.run(run_pipeline(
        product_id, 
        reviews,
        product_data.get("product_name_en"),
        product_data.get("product_name_ar")
    ))
    
    if isinstance(result, ReviewSynthesisOutput):
        result_dict = result.model_dump()
    else:
        result_dict = result

    if output_format == "json":
        console.print_json(data=result_dict)
    else:
        print_pretty_output(result_dict)

@app.command()
def run_all():
    """Run the pipeline for all 10 products and save to data/results/."""
    data = load_data()
    
    os.makedirs(os.path.join("data", "results"), exist_ok=True)
    
    async def process_all():
        for product_data in data:
            product_id = product_data["product_id"]
            reviews = product_data.get("reviews", [])
            
            console.print(f"Processing {product_id}...")
            
            result = await run_pipeline(
                product_id, 
                reviews,
                product_data.get("product_name_en"),
                product_data.get("product_name_ar")
            )
            
            if isinstance(result, ReviewSynthesisOutput):
                result_dict = result.model_dump()
            else:
                result_dict = result
                
            out_path = os.path.join("data", "results", f"{product_id}.json")
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, ensure_ascii=False, indent=2)
                
            console.print(f"[green]Saved {product_id} to {out_path}[/green]")
            
    asyncio.run(process_all())

@app.command()
def eval():
    """Run the evaluation harness."""
    # We will invoke the eval_runner script
    import subprocess
    import sys
    console.print("[bold blue]Starting Evaluation Harness...[/bold blue]")
    result = subprocess.run([sys.executable, "-m", "evals.eval_runner"], capture_output=False)
    if result.returncode != 0:
         raise typer.Exit(code=result.returncode)

if __name__ == "__main__":
    app()
