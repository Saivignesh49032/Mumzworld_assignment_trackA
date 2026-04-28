import logging
import re
from typing import Dict, Any

from .models import (
    Language, Sentiment, Urgency, ReviewInput, 
    ReviewSynthesisOutput, ExtractedInsights, 
    CredibilityAnalysis, MomsVerdict
)
from .credibility import score_credibility
from .extractor import extract_insights
from .synthesizer import generate_verdict
from .validator import validate_output

logger = logging.getLogger(__name__)

def detect_languages(raw_reviews: list[dict]) -> list[ReviewInput]:
    """
    Step 1: Language Detection
    Uses Arabic Unicode block heuristics.
    """
    classified = []
    
    # Arabic unicode range: \u0600-\u06FF, \u0750-\u077F, \u08A0-\u08FF, \uFB50-\uFDFF, \uFE70-\uFEFF
    arabic_pattern = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')
    english_pattern = re.compile(r'[a-zA-Z]')
    
    for r in raw_reviews:
        text = r.get("text", "")
        
        has_arabic = bool(arabic_pattern.search(text))
        has_english = bool(english_pattern.search(text))
        
        if has_arabic and not has_english:
            lang = Language.AR
        elif has_english and not has_arabic:
            lang = Language.EN
        elif has_arabic and has_english:
            # If mostly arabic characters vs english characters
            ar_chars = len(arabic_pattern.findall(text))
            en_chars = len(english_pattern.findall(text))
            if ar_chars > en_chars * 2:
                lang = Language.AR
            elif en_chars > ar_chars * 2:
                lang = Language.EN
            else:
                lang = Language.MIXED
        else:
            lang = Language.UNKNOWN
            
        classified.append(ReviewInput(
            review_id=r.get("review_id", "unknown"),
            text=text,
            language=lang,
            rating=r.get("rating"),
            verified_purchase=r.get("verified_purchase")
        ))
        
    return classified

def compute_confidence(
    credibility: CredibilityAnalysis, 
    credible_reviews: list[ReviewInput], 
    all_reviews: list[ReviewInput]
) -> tuple[float, list[str]]:
    """
    Step 5: Confidence Scoring & Uncertainty Detection
    """
    flags = []
    
    # Base confidence off credibility score
    confidence = credibility.credibility_score
    
    # Penalty for low volume
    if credibility.reviews_used_for_synthesis < 5:
        confidence = min(confidence, 0.6)
        flags.append(f"Only {credibility.reviews_used_for_synthesis} credible reviews available — verdict may not be representative")
        
    if credibility.reviews_used_for_synthesis == 0:
        confidence = 0.0
        
    # Check language coverage
    langs_present = set(r.language for r in credible_reviews)
    if Language.AR not in langs_present and Language.MIXED not in langs_present:
        # Penalize confidence slightly if missing AR
        confidence = max(0.0, confidence - 0.1)
        flags.append("No Arabic reviews found — Arabic verdict based on EN content only")
        
    if Language.EN not in langs_present and Language.MIXED not in langs_present:
        confidence = max(0.0, confidence - 0.1)
        flags.append("No English reviews found — English verdict based on AR content only")

    return round(confidence, 2), flags

async def run_pipeline(product_id: str, reviews_input: list, product_name_en: str = None, product_name_ar: str = None) -> ReviewSynthesisOutput | dict:
    """
    Main orchestration.
    Returns either ReviewSynthesisOutput or a dictionary representing PipelineError.
    """
    # Ensure all reviews are dictionaries (converts Pydantic objects if needed)
    raw_reviews = []
    for r in reviews_input:
        if hasattr(r, "model_dump"):
            raw_reviews.append(r.model_dump())
        elif isinstance(r, dict):
            raw_reviews.append(r)
        else:
            # Fallback for unexpected types
            raw_reviews.append(dict(r))

    logger.info(f"Starting pipeline for {product_id} with {len(raw_reviews)} reviews")
    
    processing_notes = []
    
    # Edge case: Empty list
    if not raw_reviews:
        logger.warning(f"Product {product_id} has no reviews.")
        empty_output = {
            "product_id": product_id,
            "product_name_en": product_name_en,
            "product_name_ar": product_name_ar,
            "extracted_insights": {
                "pros": [], "cons": [], "safety_concerns": [], 
                "sizing_fit_notes": None, "authenticity_concerns": [], 
                "most_mentioned_topics": []
            },
            "credibility": {
                "total_reviews_input": 0, "reviews_excluded": 0, "exclusion_reasons": [],
                "credibility_score": 0.0, "reviews_used_for_synthesis": 0
            },
            "verdict": {
                "verdict_en": "No reviews available.",
                "verdict_ar": "لا توجد تقييمات متوفرة.",
                "recommendation": "insufficient_data",
                "recommendation_icon": "❓"
            },
            "overall_sentiment": "insufficient_data",
            "urgency": "normal",
            "confidence_score": 0.0,
            "uncertainty_flags": ["No reviews provided in input batch."],
            "review_language_breakdown": {},
            "processing_notes": ["Pipeline received empty review list."]
        }
        valid_obj, err = validate_output(empty_output)
        if err:
            return err.model_dump()
        return valid_obj

    # Step 1: Language Detection
    classified_reviews = detect_languages(raw_reviews)
    lang_breakdown = {}
    for r in classified_reviews:
        lang_breakdown[r.language.value] = lang_breakdown.get(r.language.value, 0) + 1
        
    # Step 2: Credibility Scoring
    credibility, credible_reviews = await score_credibility(classified_reviews)
    
    # Step 3: Insight Extraction
    insights, ext_note = await extract_insights(credible_reviews)
    if ext_note:
        processing_notes.append(ext_note)
        
    # Step 4: Bilingual Verdict
    verdict, synth_note = await generate_verdict(insights, credibility.credibility_score, len(credible_reviews))
    if synth_note:
        processing_notes.append(synth_note)
        
    # Step 5: Confidence & Uncertainty
    confidence, flags = compute_confidence(credibility, credible_reviews, classified_reviews)
    
    # Determine Sentiment and Urgency
    sentiment = Sentiment.MIXED
    if confidence < 0.5:
        sentiment = Sentiment.INSUFFICIENT_DATA
    elif len(insights.pros) > len(insights.cons) + 1:
        sentiment = Sentiment.POSITIVE
    elif len(insights.cons) > len(insights.pros) + 1:
        sentiment = Sentiment.NEGATIVE
        
    urgency = Urgency.NORMAL
    if insights.safety_concerns:
        urgency = Urgency.CRITICAL
    elif sentiment == Sentiment.NEGATIVE and credibility.reviews_used_for_synthesis > 5:
        urgency = Urgency.HIGH
        
    # If confidence is very low, override recommendation
    if confidence < 0.5 and verdict.recommendation != "insufficient_data":
        verdict.recommendation = "insufficient_data"
        verdict.recommendation_icon = "❓"

    # Step 6: Schema Validation
    raw_output = {
        "product_id": product_id,
        "product_name_en": product_name_en,
        "product_name_ar": product_name_ar,
        "extracted_insights": insights.model_dump(),
        "credibility": credibility.model_dump(),
        "verdict": verdict.model_dump(),
        "overall_sentiment": sentiment.value,
        "urgency": urgency.value,
        "confidence_score": confidence,
        "uncertainty_flags": flags,
        "review_language_breakdown": lang_breakdown,
        "processing_notes": processing_notes
    }
    
    valid_obj, error = validate_output(raw_output)
    
    if error:
        return error.model_dump()
        
    return valid_obj
