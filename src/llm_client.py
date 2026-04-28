import os
import json
import logging
import httpx
import asyncio
from dotenv import load_dotenv

load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_PRIMARY = os.getenv("MODEL_PRIMARY", "meta-llama/llama-3.3-70b-instruct:free")
MODEL_FALLBACK = os.getenv("MODEL_FALLBACK", "deepseek/deepseek-r1:free")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

class OpenRouterClient:
    def __init__(self):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.groq_url = "https://api.groq.com/openai/v1/chat/completions"
        
        self.primary_model = os.getenv("MODEL_PRIMARY", "google/gemini-2.0-flash-exp:free")
        self.fallback_model = os.getenv("MODEL_FALLBACK", "mistralai/mistral-7b-instruct:free")

        if not self.api_key and not self.groq_key:
            logger.warning("No API keys set. LLM calls will fail.")
        
        self.headers = {
            "Authorization": f"Bearer {self.api_key or self.groq_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://mumzworld-review-synth",
            "X-Title": "Mumzworld Review Synth"
        }
        
    async def chat_completion(
        self, 
        messages: list[dict], 
        temperature: float = 0.3,
        json_mode: bool = True
    ) -> dict:
        """
        Calls OpenRouter API with 3 retries and fallback logic.
        """
        payload = {
            "model": MODEL_PRIMARY,
            "messages": messages,
            "temperature": temperature,
        }
        
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
            
        # Try primary model
        result = await self._call_with_retries(payload)
        
        if not result["success"]:
            logger.warning(f"Primary model {MODEL_PRIMARY} failed. Trying fallback {MODEL_FALLBACK}...")
            payload["model"] = MODEL_FALLBACK
            # DeepSeek R1 often doesn't strictly support json_object response_format on OpenRouter, 
            # but we'll try keeping it or let it fail gracefully.
            fallback_result = await self._call_with_retries(payload)
            return fallback_result
            
        return result

    async def _call_with_retries(self, payload: dict, max_retries: int = 3) -> dict:
        """
        Execute API call with exponential backoff (1s, 2s, 4s).
        Dynamically routes to Groq or OpenRouter.
        """
        delays = [1, 2, 4]
        model_name = payload.get("model", "").lower()
        
        # Routing logic
        is_groq = any(x in model_name for x in ["llama-3", "llama3", "mixtral", "gemma"]) or (self.groq_key and not self.api_key)
        url = self.groq_url if is_groq else self.base_url
        key = self.groq_key if is_groq else self.api_key
        
        if not key:
            return {
                "success": False, "model": payload["model"], "content": None, "usage": None,
                "error": f"No API key found for {'Groq' if is_groq else 'OpenRouter'}"
            }

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }
        
        if not is_groq:
            headers["HTTP-Referer"] = "https://mumzworld-review-synth"
            headers["X-Title"] = "Mumzworld Review Synth"
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            for attempt in range(max_retries):
                try:
                    response = await client.post(url, headers=headers, json=payload)
                    
                    if response.status_code == 200:
                        data = response.json()
                        usage = data.get("usage", {})
                        logger.info(f"LLM Success | Provider: {'Groq' if is_groq else 'OpenRouter'} | Model: {payload['model']}")
                        
                        return {
                            "success": True,
                            "model": payload["model"],
                            "content": data["choices"][0]["message"]["content"],
                            "usage": usage,
                            "error": None
                        }
                    else:
                        error_msg = f"HTTP {response.status_code}: {response.text}"
                        logger.error(f"Attempt {attempt + 1} failed: {error_msg}")
                        
                except Exception as e:
                    logger.error(f"Attempt {attempt + 1} failed with exception: {str(e)}")
                    error_msg = str(e)
                
                if attempt < max_retries - 1:
                    await asyncio.sleep(delays[attempt])
                    
        return {
            "success": False,
            "model": payload["model"],
            "content": None,
            "usage": None,
            "error": error_msg
        }

# Singleton instance
llm_client = OpenRouterClient()
