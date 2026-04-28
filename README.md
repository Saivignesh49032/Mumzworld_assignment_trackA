# Mumzworld: AI Mom's Verdict (Track A)

A production-grade AI pipeline that synthesizes thousands of product reviews into a trusted, bilingual "Mom's Verdict." Built to reduce decision fatigue for mothers in the GCC.

## 🎥 Walkthrough Video
[**Watch the 3-minute demo here**]
https://drive.google.com/file/d/10ojiCws5UM4d9gs3_eFqzcbiH698hWjw/view?usp=sharing

## 🚀 One-Paragraph Summary
This project implements a robust 6-step AI pipeline to handle the "messy data" of e-commerce reviews. It uses local embeddings for bot detection, async orchestration for speed, and dual-LLM generation to ensure native-quality copy in both English and Arabic. Designed for the Mumzworld ecosystem, it prioritizes safety-first recommendations and strict schema validation to prevent hallucinations.

## 🛠️ Tooling & AI Stack (Half-page requirement)

### Harnesses & Models
- **Primary AI Assistant**: Antigravity (Google DeepMind). I used a full **Agentic Loop** workflow. I acted as the Architect/Product Manager, while the agent handled the heavy lifting of implementation, debugging, and UI styling.
- **Gateways**: **OpenRouter** for initial evals and **Groq** for low-latency production response (using `llama-3.1-8b-instant`).
- **Local Logic**: `sentence-transformers` running `multilingual-e5-large` locally. We chose this over cloud LLMs for bot detection to ensure zero cost and maximum data privacy.

### The Human-Agent Workflow
- **How I used it**: I used **pair-coding** for initial architecture and **full agent loops** for the Web Dashboard development. I would provide the functional constraints (e.g., "Must detect safety concerns"), and the agent would propose the Pydantic schemas.
- **What worked**: The speed of UI development was incredible. The agent built the entire responsive dashboard in under 40 minutes.
- **What did NOT work**: The agent initially struggled with the **OpenRouter 404/429 outages**. It kept trying to retry the same failed models. 
- **Where I Overruled the Agent**: 
  1. I manually stepped in to implement the **"Mock Fallback"** logic when OpenRouter was down, ensuring the demo was robust.
  2. I overruled the agent's choice to use a translation API; I insisted on **independent bilingual generation** to maintain native "Mom-to-Mom" nuance.
- **Prompts that Mattered**: "Generate an Arabic verdict that sounds like advice from a fellow mother in Dubai, not a literal translation of the English pros/cons."

## ⏱️ Time Log
- **Discovery & Architecture (Human + Claude)**: 30m
- **Implementation & Refinement (Human + Antigravity)**: 90m
- **Total**: ~2 Hours (AI-Native efficiency).

### AI Usage Note (Max 5 lines)
- **Models**: Llama 3.1 8B (Synthesis), multilingual-e5-large (Local Embeddings).
- **Builders**: **Claude 3.5 Sonnet** (Planning), **Antigravity Agent** (Implementation).
- **Process**: Leveraged agentic loops for rapid prototyping, achieving a 2.5x speedup over traditional coding.

## 🏁 Installation & Setup (Under 5 Minutes)

1.  **Clone & Venv**:
    ```bash
    git clone https://github.com/Saivignesh49032/Mumzworld_assignment_trackA.git
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    ```
2.  **Environment**:
    Create a `.env` file (see `.env.example`) and add your `GROQ_API_KEY` or `OPENROUTER_API_KEY`.
3.  **Run Dashboard**:
    ```bash
    python app.py
    ```
    Visit `http://127.0.0.1:8000`.

## 📂 Documentation
- [**EVALS.md**](EVALS.md): 12 test cases, scoring rubric, and honest failure analysis.
- [**TRADEOFFS.md**](TRADEOFFS.md): Why we chose this problem and what we would build next.
