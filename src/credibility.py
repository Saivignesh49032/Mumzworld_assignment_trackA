import re
import logging
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Tuple

from .models import CredibilityAnalysis, ReviewInput

logger = logging.getLogger(__name__)

# Global model instance for lazy loading
_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading sentence-transformers multilingual-e5-large...")
        _embedding_model = SentenceTransformer('intfloat/multilingual-e5-large')
    return _embedding_model

async def score_credibility(reviews: list[ReviewInput]) -> Tuple[CredibilityAnalysis, list[ReviewInput]]:
    """
    Evaluates a list of reviews for credibility.
    Uses embeddings to find near-duplicates (bots) and heuristics for low-quality reviews.
    """
    total_input = len(reviews)
    if total_input == 0:
        return CredibilityAnalysis(
            total_reviews_input=0,
            reviews_excluded=0,
            exclusion_reasons=[],
            credibility_score=0.0,
            reviews_used_for_synthesis=0
        ), []

    excluded_ids = set()
    exclusion_reasons = []

    # 1. Heuristic checks
    for r in reviews:
        text = r.text.strip()
        
        # Check for very short reviews
        if len(text) < 10:
            excluded_ids.add(r.review_id)
            exclusion_reasons.append(f"Review {r.review_id} excluded: Too short to be meaningful (<10 chars)")
            continue
            
        # Check for generic/empty content
        generic_pattern = re.compile(r"^(good|great|excellent|nice|perfect)(\s*(product|item))?$", re.IGNORECASE)
        if generic_pattern.match(text):
            excluded_ids.add(r.review_id)
            exclusion_reasons.append(f"Review {r.review_id} excluded: No specific feedback beyond generic praise")
            continue

        # Rating contradiction (if rating is provided)
        # Very simple heuristic: rating 1 or 2 but says "love it", "great"
        if r.rating is not None and r.rating <= 2:
            if "love" in text.lower() or "great" in text.lower() or "excellent" in text.lower():
                excluded_ids.add(r.review_id)
                exclusion_reasons.append(f"Review {r.review_id} excluded: Rating ({r.rating}) contradicts review text sentiment")

    # 2. Embedding-based near-duplicate detection
    # Only embed reviews that passed heuristics
    reviews_to_embed = [r for r in reviews if r.review_id not in excluded_ids]
    
    if len(reviews_to_embed) > 1:
        model = get_embedding_model()
        # e5 models require "passage: " prefix
        texts = [f"passage: {r.text}" for r in reviews_to_embed]
        embeddings = model.encode(texts)
        
        sim_matrix = cosine_similarity(embeddings)
        
        # Find pairs with similarity > 0.92
        duplicate_sets = []
        visited = set()
        
        for i in range(len(reviews_to_embed)):
            if i in visited:
                continue
            
            current_dup_set = {i}
            for j in range(i + 1, len(reviews_to_embed)):
                if sim_matrix[i][j] > 0.92:
                    current_dup_set.add(j)
                    visited.add(j)
                    
            if len(current_dup_set) > 1:
                duplicate_sets.append(current_dup_set)
                visited.update(current_dup_set)
                
        # For each set of duplicates, keep the first one, exclude the rest
        for dup_set in duplicate_sets:
            indices = list(dup_set)
            indices.sort()
            kept_idx = indices[0]
            
            for drop_idx in indices[1:]:
                drop_review = reviews_to_embed[drop_idx]
                kept_review = reviews_to_embed[kept_idx]
                excluded_ids.add(drop_review.review_id)
                exclusion_reasons.append(
                    f"Review {drop_review.review_id} excluded: Likely bot/duplicate (high similarity to {kept_review.review_id})"
                )

    credible_reviews = [r for r in reviews if r.review_id not in excluded_ids]
    reviews_excluded = len(excluded_ids)
    
    # Calculate credibility score based on percentage of credible reviews
    # Penalize more if there are many excluded reviews
    if total_input > 0:
        base_score = len(credible_reviews) / total_input
        # Slight penalty for having duplicates at all
        penalty = 0.1 if any("Likely bot" in r for r in exclusion_reasons) else 0.0
        credibility_score = max(0.0, min(1.0, base_score - penalty))
    else:
        credibility_score = 0.0

    analysis = CredibilityAnalysis(
        total_reviews_input=total_input,
        reviews_excluded=reviews_excluded,
        exclusion_reasons=exclusion_reasons,
        credibility_score=round(credibility_score, 2),
        reviews_used_for_synthesis=len(credible_reviews)
    )

    return analysis, credible_reviews
