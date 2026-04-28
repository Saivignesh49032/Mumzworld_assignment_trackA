import json
import logging
import asyncio
from typing import Tuple, Optional

from .models import MomsVerdict, ExtractedInsights
from .llm_client import llm_client

logger = logging.getLogger(__name__)

EN_SYSTEM_PROMPT = """
You are a trusted mom friend helping another mom decide on a baby product. 
Write 2-3 sentences in natural, warm English. 
Be specific about what works and what to watch out for. 
Do not use marketing language. 
Do not invent facts not supported by the insights provided.
"""

AR_SYSTEM_PROMPT = """
أنتِ أم خبيرة تساعدين أماً أخرى في اتخاذ قرار الشراء.
اكتبي 2-3 جمل بالعربية الفصحى المبسطة أو العامية الخليجية الراقية.
كوني محددة وصادقة. لا تخترعي معلومات غير موجودة في التقييمات.
لا تترجمي النص الإنجليزي — اكتبي باستقلالية بناءً على نفس المعلومات.
"""

async def generate_verdict(insights: ExtractedInsights, credibility_score: float, review_count: int) -> Tuple[MomsVerdict, Optional[str]]:
    """
    Generate bilingual verdicts using two independent LLM calls.
    Computes recommendation status based on insights and data volume.
    """
    if review_count == 0 or credibility_score < 0.2:
        return MomsVerdict(
            verdict_en="Not enough reliable reviews to provide a verdict.",
            verdict_ar="لا توجد تقييمات موثوقة كافية لتقديم رأي.",
            recommendation="insufficient_data",
            recommendation_icon="❓"
        ), "Insufficient data for verdict generation."

    insights_json = insights.model_dump_json(exclude_none=True)
    
    user_prompt = f"""
Based on these extracted insights, generate your verdict.

INSIGHTS:
{insights_json}

Return ONLY a JSON object with this key:
"verdict": "Your 2-3 sentence verdict here"
"""

    en_messages = [
        {"role": "system", "content": EN_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]
    
    ar_messages = [
        {"role": "system", "content": AR_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    logger.info("Generating EN and AR verdicts concurrently...")
    
    # Run both calls concurrently
    en_task = llm_client.chat_completion(en_messages, temperature=0.3, json_mode=True)
    ar_task = llm_client.chat_completion(ar_messages, temperature=0.3, json_mode=True)
    
    en_res, ar_res = await asyncio.gather(en_task, ar_task)
    
    processing_notes = []
    
    # Parse EN
    verdict_en = "Verdict unavailable."
    if en_res["success"]:
        try:
            content = en_res["content"]
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].strip()
            data = json.loads(content)
            verdict_en = data.get("verdict", content)
        except Exception as e:
            logger.error(f"Failed to parse EN verdict: {e}")
            processing_notes.append("Failed to parse EN verdict JSON.")
            verdict_en = en_res["content"]
    else:
        processing_notes.append(f"EN Verdict call failed: {en_res.get('error')}")

    # Parse AR
    verdict_ar = "الرأي غير متوفر."
    if ar_res["success"]:
        try:
            content = ar_res["content"]
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].strip()
            data = json.loads(content)
            verdict_ar = data.get("verdict", content)
        except Exception as e:
            logger.error(f"Failed to parse AR verdict: {e}")
            processing_notes.append("Failed to parse AR verdict JSON.")
            verdict_ar = ar_res["content"]
    else:
        processing_notes.append(f"AR Verdict call failed: {ar_res.get('error')}")

    # Determine recommendation based on heuristics
    recommendation = "mixed"
    recommendation_icon = "🔄"
    
    if review_count < 5 or credibility_score < 0.5:
        recommendation = "insufficient_data"
        recommendation_icon = "❓"
    elif insights.safety_concerns:
        recommendation = "not_recommended"
        recommendation_icon = "❌"
    elif not insights.cons and len(insights.pros) >= 2:
        recommendation = "highly_recommended"
        recommendation_icon = "✅"
    elif len(insights.pros) > len(insights.cons):
        if len(insights.cons) > 0:
            recommendation = "recommended_with_caveats"
            recommendation_icon = "⚠️"
        else:
            recommendation = "highly_recommended"
            recommendation_icon = "✅"
    elif len(insights.cons) > len(insights.pros):
        recommendation = "not_recommended"
        recommendation_icon = "❌"

    return MomsVerdict(
        verdict_en=verdict_en,
        verdict_ar=verdict_ar,
        recommendation=recommendation,
        recommendation_icon=recommendation_icon
    ), "; ".join(processing_notes) if processing_notes else None
