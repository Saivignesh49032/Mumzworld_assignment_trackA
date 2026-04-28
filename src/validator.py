import logging
from typing import Tuple, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity

from .models import ReviewSynthesisOutput, PipelineError
from .credibility import get_embedding_model

logger = logging.getLogger(__name__)

def validate_output(data: dict) -> Tuple[ReviewSynthesisOutput | None, PipelineError | None]:
    """
    Validates the constructed dictionary against the ReviewSynthesisOutput Pydantic schema.
    Returns the valid object, or a structured PipelineError.
    """
    try:
        # Check for empty strings in key string fields where they are not allowed
        _check_empty_strings(data)
        
        # Pydantic validation
        output = ReviewSynthesisOutput(**data)
        
        # Cross-lingual translation check
        _check_translation_similarity(output)
        
        return output, None
        
    except ValueError as e:
        logger.error(f"Schema validation failed: {e}")
        error = PipelineError(
            product_id=data.get("product_id", "unknown"),
            error_message=f"Validation error: {str(e)}",
            stage="validation",
            partial_output=data
        )
        return None, error
    except Exception as e:
        logger.error(f"Unexpected validation error: {e}")
        error = PipelineError(
            product_id=data.get("product_id", "unknown"),
            error_message=f"Unexpected error: {str(e)}",
            stage="validation",
            partial_output=data
        )
        return None, error

def _check_empty_strings(data: dict):
    """
    Ensure no required string fields are just empty strings ("").
    """
    if "verdict" in data:
        v = data["verdict"]
        if v.get("verdict_en") == "":
            raise ValueError("verdict_en cannot be empty string")
        if v.get("verdict_ar") == "":
            raise ValueError("verdict_ar cannot be empty string")

def _check_translation_similarity(output: ReviewSynthesisOutput):
    """
    Checks if verdict_ar is likely a direct translation of verdict_en.
    If so, adds a warning to uncertainty_flags.
    """
    en_text = output.verdict.verdict_en
    ar_text = output.verdict.verdict_ar
    
    if not en_text or not ar_text or en_text == "Verdict unavailable." or ar_text == "الرأي غير متوفر.":
        return
        
    try:
        model = get_embedding_model()
        # Prefix required by e5
        en_emb = model.encode([f"passage: {en_text}"])
        ar_emb = model.encode([f"passage: {ar_text}"])
        
        sim = cosine_similarity(en_emb, ar_emb)[0][0]
        
        # e5-large aligns translations very well. > 0.9 often means direct translation
        if sim > 0.90:
            logger.warning(f"High similarity ({sim:.2f}) between EN and AR verdicts. May be translation.")
            flag = "Arabic verdict has very high semantic similarity to English verdict; may lack independent native generation."
            if flag not in output.uncertainty_flags:
                output.uncertainty_flags.append(flag)
    except Exception as e:
        logger.warning(f"Translation similarity check failed: {e}")
        output.processing_notes.append(f"Could not verify translation independence: {e}")
