import json
import logging
from typing import Optional, Tuple

from .models import ExtractedInsights, ReviewInput
from .llm_client import llm_client

logger = logging.getLogger(__name__)

EXTRACTOR_SYSTEM_PROMPT = """
You are a product analyst for Mumzworld, a Middle East e-commerce platform for mothers. 
Extract structured insights from the provided reviews.

CRITICAL INSTRUCTIONS:
- Be specific — do not write "good quality" when you can write "customers praise the padded straps and buckle safety rating".
- If a field has no evidence in the reviews, return an empty list or null.
- DO NOT INVENT INFORMATION.
- Process BOTH English and Arabic reviews correctly.
"""

async def extract_insights(reviews: list[ReviewInput]) -> Tuple[ExtractedInsights, Optional[str]]:
    """
    Extract structured insights from a list of credible reviews.
    Returns the ExtractedInsights object and any processing note.
    """
    if not reviews:
        # Empty insights if no reviews
        return ExtractedInsights(
            pros=[], cons=[], safety_concerns=[], 
            sizing_fit_notes=None, authenticity_concerns=[], 
            most_mentioned_topics=[]
        ), "No credible reviews available for extraction."

    # Format reviews for prompt
    review_texts = []
    for r in reviews:
        rating_str = f"Rating: {r.rating}/5 | " if r.rating else ""
        review_texts.append(f"Review {r.review_id} ({rating_str}Lang: {r.language.value}):\n{r.text}")
        
    reviews_payload = "\n\n".join(review_texts)
    
    user_prompt = f"""
Please analyze the following product reviews and extract insights according to the JSON schema.
If there is no information for a field, use an empty list [] or null.

REVIEWS:
{reviews_payload}

Expected JSON format:
{{
    "pros": ["string"],
    "cons": ["string"],
    "safety_concerns": ["string"],
    "sizing_fit_notes": "string or null",
    "authenticity_concerns": ["string"],
    "most_mentioned_topics": ["string"]
}}
"""

    messages = [
        {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]
    
    logger.info(f"Extracting insights for {len(reviews)} reviews...")
    response = await llm_client.chat_completion(messages, temperature=0.3, json_mode=True)
    
    if not response["success"]:
        logger.error(f"Insight extraction failed: {response.get('error')}")
        # Return empty insights on failure to not crash pipeline
        return ExtractedInsights(
            pros=[], cons=[], safety_concerns=[], 
            sizing_fit_notes=None, authenticity_concerns=[], 
            most_mentioned_topics=[]
        ), f"Extraction failed: {response.get('error')}"
        
    content = response["content"]
    processing_note = None
    
    try:
        # Handle cases where model wraps JSON in markdown block
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].strip()
            
        data = json.loads(content)
        insights = ExtractedInsights(**data)
        return insights, None
    except Exception as e:
        logger.error(f"Failed to parse extraction output: {e}\nOutput: {content}")
        processing_note = f"Failed to parse insights JSON: {str(e)}"
        
        return ExtractedInsights(
            pros=[], cons=[], safety_concerns=[], 
            sizing_fit_notes=None, authenticity_concerns=[], 
            most_mentioned_topics=[]
        ), processing_note
