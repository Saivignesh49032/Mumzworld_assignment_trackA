from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum

class Language(str, Enum):
    EN = "en"
    AR = "ar"
    MIXED = "mixed"
    UNKNOWN = "unknown"

class Sentiment(str, Enum):
    POSITIVE = "positive"
    MIXED = "mixed"
    NEGATIVE = "negative"
    INSUFFICIENT_DATA = "insufficient_data"

class Urgency(str, Enum):
    CRITICAL = "critical"   # safety concern flagged
    HIGH = "high"           # strong negative pattern
    NORMAL = "normal"

class ReviewInput(BaseModel):
    review_id: str
    text: str
    user_id: Optional[str] = None
    language: Optional[Language] = None
    rating: Optional[float] = None
    verified_purchase: Optional[bool] = None

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, key):
        return getattr(self, key)

class ExtractedInsights(BaseModel):
    pros: list[str] = Field(description="Specific positive points, max 5")
    cons: list[str] = Field(description="Specific negative points, max 5")
    safety_concerns: list[str] = Field(
        description="Any safety issues mentioned. Empty list if none."
    )
    sizing_fit_notes: Optional[str] = Field(
        default=None,
        description="Any sizing or fit feedback. Null if not applicable."
    )
    authenticity_concerns: list[str] = Field(
        description="Any counterfeit or quality mismatch concerns. Empty if none."
    )
    most_mentioned_topics: list[str] = Field(
        description="Top 3-5 recurring themes across all reviews"
    )

class CredibilityAnalysis(BaseModel):
    total_reviews_input: int
    reviews_excluded: int
    exclusion_reasons: list[str] = Field(
        description="E.g. ['3 reviews flagged as likely bot (repetitive phrasing)', '1 review excluded: no content beyond rating']"
    )
    credibility_score: float = Field(
        ge=0.0, le=1.0,
        description="0=low quality review pool, 1=high quality"
    )
    reviews_used_for_synthesis: int

class MomsVerdict(BaseModel):
    verdict_en: str = Field(
        description="2-3 sentence native English verdict. Specific, not generic. Reads like advice from a fellow mom, not marketing copy."
    )
    verdict_ar: str = Field(
        description="2-3 sentence native Arabic verdict. NOT a translation of verdict_en. Independently generated for native fluency."
    )
    recommendation: str = Field(
        description="One of: 'highly_recommended' | 'recommended_with_caveats' | 'mixed' | 'not_recommended' | 'insufficient_data'"
    )
    recommendation_icon: str = Field(
        description="One of: '✅' | '⚠️' | '🔄' | '❌' | '❓'"
    )

class ReviewSynthesisOutput(BaseModel):
    product_id: str
    product_name_en: Optional[str] = None
    product_name_ar: Optional[str] = None
    
    # Core outputs
    extracted_insights: ExtractedInsights
    credibility: CredibilityAnalysis
    verdict: MomsVerdict
    overall_sentiment: Sentiment
    urgency: Urgency
    
    # Confidence & uncertainty
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="Overall confidence in the synthesis. Below 0.6 = low."
    )
    uncertainty_flags: list[str] = Field(
        description="Explicit flags when the model is unsure. E.g.: 'Only 3 reviews available — verdict may not be representative', 'Reviews span 2+ product variants — insights may be mixed', 'No Arabic reviews found — Arabic verdict based on EN content only'"
    )
    
    # Metadata
    review_language_breakdown: dict[str, int] = Field(
        description="E.g. {'en': 8, 'ar': 4, 'mixed': 2}"
    )
    processing_notes: list[str] = Field(
        description="Non-critical notes about the synthesis process"
    )

    @field_validator('confidence_score')
    @classmethod
    def confidence_must_be_low_if_few_reviews(cls, v, info):
        # If credibility data is available and reviews_used < 5,
        # confidence should not exceed 0.6
        if info.data.get('credibility'):
            reviews_used = info.data['credibility'].reviews_used_for_synthesis
            if reviews_used < 5 and v > 0.6:
                return 0.6
        return v

# Additional internal models for pipeline
class ProductReviewBatch(BaseModel):
    product_id: str
    product_name_en: Optional[str] = None
    product_name_ar: Optional[str] = None
    reviews: list[dict]

class PipelineError(BaseModel):
    product_id: str
    error_message: str
    stage: str
    partial_output: Optional[dict] = None
