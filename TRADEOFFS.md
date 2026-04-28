# Architecture & Tradeoffs

## 🎯 Problem Selection: Why Review Synthesis?

We chose **Review Synthesis** because it maps to a critical friction point on the Mumzworld platform. When a mother is shopping for a high-stakes item (like car seats or formula), she often faces 50+ reviews in mixed languages. 

Reading all of them is impossible for a busy parent. By providing a **structured, bilingual signal**, we:
1.  **Build Trust**: By proactively flagging safety issues.
2.  **Save Time**: Reducing the decision-making process from 15 minutes to 30 seconds.
3.  **Ensure Quality**: Our credibility engine filters out the noise/bots that often pollute e-commerce reviews.

## Why separate EN + AR LLM calls?
The naive approach is: *Extract in English -> Generate Verdict in English -> Translate to Arabic.*
This approach fails because translated text often reads like marketing copy and loses cultural nuance. GCC Arabic mothers use specific dialects (Gulf Arabic), phrasing ("والله", "ما شاء الله"), and cultural framing that differ from Western expats. By feeding the same structured `ExtractedInsights` to two *independent* LLM calls with persona-specific prompts, we ensure native fluency in both languages.

## Why `multilingual-e5-large` for embeddings?
To detect bot networks (copy-paste reviews), we need high-quality semantic similarity matching.
- **Why not OpenAI API?** API costs scale linearly with review volume.
- **Why e5-large?** It handles mixed English/Arabic text exceptionally well, allowing us to detect if a bot translates an English review into Arabic to spam the product. Running it locally (via `sentence-transformers`) shifts the cost to upfront compute rather than recurring API fees.

## Why Python orchestration over LangChain/LangGraph?
LangChain adds significant abstraction overhead, making debugging silent failures (like a swallowed JSON parse error) incredibly frustrating. For a pipeline with a clear, linear 6-step flow (Detect -> Score -> Extract -> Synthesize -> Confidence -> Validate), pure Python with `asyncio` is far more readable, maintainable, and deterministic. It allows us to explicitly handle errors and pass exact JSON payloads without fighting chain abstractions.

## What was cut and why?
- **Real-time FastAPI Endpoint**: Cut to focus on core pipeline logic and evals. The CLI proves the concept; wrapping it in FastAPI is trivial later.
- **Multimodal (Image) Input**: The prompt focuses on text reviews. Processing customer images for defects was cut to keep the scope manageable for the timeframe.
- **Database Persistence**: Cut in favor of JSON file output to simplify setup and review for evaluators.

## What to build next (v2)
1. **Real-time API Endpoint**: Wrap the `run_pipeline` function in FastAPI to serve the frontend.
2. **Review Translation Storage**: Since we detect language in Step 1, we could automatically translate all AR reviews to EN and vice-versa, displaying them below the verdict so users can read the raw data in their preferred language.
3. **Sentiment Trend Analysis**: Track how the verdict and confidence score change over time as new batches of reviews come in, alerting product managers if a formerly "Highly Recommended" product suddenly drops to "Mixed" due to a bad manufacturing batch.
