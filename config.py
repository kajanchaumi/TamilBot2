"""
config.py
─────────────────────────────────────────────────────────────────
Central configuration for the Tamil Cyber-Safety RAG Chatbot.

All tunable parameters live here.  Import with:
    from config import RETRIEVER_TOP_K, MAX_CONTEXT_TOKENS, ...
─────────────────────────────────────────────────────────────────
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ══════════════════════════════════════════════════════════════════
# API Keys  (read from .env)
# ══════════════════════════════════════════════════════════════════
PINECONE_API_KEY           = os.environ.get("PINECONE_API_KEY", "")
HUGGINGFACEHUB_API_TOKEN   = os.environ.get("HUGGINGFACEHUB_API_TOKEN", "")
OPENAI_API_KEY             = os.environ.get("OPENAI_API_KEY", "")

# ══════════════════════════════════════════════════════════════════
# Pinecone
# ══════════════════════════════════════════════════════════════════
#PINECONE_INDEX_NAME        = "cyberchatbot"
#PINECONE_INDEX_NAME        = "final-1024"
PINECONE_INDEX_NAME        = "new-1024"
PINECONE_EMBED_DIM         = 1024   # intfloat/multilingual-e5-large

# ══════════════════════════════════════════════════════════════════
# Embeddings
# ══════════════════════════════════════════════════════════════════

EMBEDDING_MODEL_NAME       = "intfloat/multilingual-e5-large"

# ══════════════════════════════════════════════════════════════════
# LLM
# ══════════════════════════════════════════════════════════════════
#LLM_REPO_ID                = "meta-llama/Meta-Llama-3-70B-Instruct"
LLM_REPO_ID                = "meta-llama/Llama-3.3-70B-Instruct"

LLM_TEMPERATURE            = 0.4
LLM_MAX_NEW_TOKENS         = 700

# ══════════════════════════════════════════════════════════════════
# Retrieval
# ══════════════════════════════════════════════════════════════════
RETRIEVER_TOP_K            = 8    # global top-K returned to pipeline
RETRIEVER_TOP_K_PER_NS     = 10   # candidates per Pinecone namespace before merge

# ══════════════════════════════════════════════════════════════════
# Context Window / Token Budget
# ══════════════════════════════════════════════════════════════════
# Approximate token budgets (1 token ≈ 4 chars for English/Tamil mix)
MAX_CONTEXT_TOKENS         = 2500   # retrieved-docs block
MAX_HISTORY_TOKENS         = 800    # conversation history block
MAX_HISTORY_TURNS          = 5      # verbatim turns kept before summarising
SUMMARIZE_AFTER_TURNS      = 8      # trigger summarisation after this many turns

# ══════════════════════════════════════════════════════════════════
# Safety & Domain
# ══════════════════════════════════════════════════════════════════
# Cyber-safety keyword list used for the fast-path domain heuristic.
# The LLM classifier is called for borderline cases.
CYBER_SAFETY_KEYWORDS = [
    # ── English ──────────────────────────────────────────────────
    "phishing", "malware", "ransomware", "hacking", "cyber", "password",
    "privacy", "security", "scam", "fraud", "virus", "firewall", "vpn",
    "encryption", "two-factor", "authentication", "2fa", "breach",
    "identity theft", "social engineering", "data leak", "online safety",
    "spoofing", "cyberbullying", "sextortion", "deepfake", "spyware",
    "keylogger", "trojan", "botnet", "ddos", "zero-day", "phishing link",
    "safe browsing", "cyber crime", "account hacked", "otp fraud",
    # ── Tamil script ─────────────────────────────────────────────
    "சைபர்", "பாதுகாப்பு", "மோசடி", "கடவுச்சொல்", "தனியுரிமை",
    "வைரஸ்", "ஹேக்கர்", "ஃபிஷிங்", "சைபர் குற்றம்", "ஆன்லைன் பாதுகாப்பு",
    "இணைய மோசடி", "அடையாள திருட்டு",
    # ── Tanglish ─────────────────────────────────────────────────
    "cyber crime", "online fraud", "password", "hack pannuvanga",
    "scam message", "otp share pannathey", "phishing link",
]

# ══════════════════════════════════════════════════════════════════
# Flask
# ══════════════════════════════════════════════════════════════════
FLASK_SECRET_KEY           = os.environ.get("FLASK_SECRET_KEY", os.urandom(32).hex())
FLASK_HOST                 = "0.0.0.0"
FLASK_PORT                 = 6060
FLASK_DEBUG                = False

# ── Supabase (add these 3 lines) ──────────────────────────────
SUPABASE_URL         = os.environ.get("SUPABASE_URL", "")
SUPABASE_ANON_KEY    = os.environ.get("SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY", "")

# ══════════════════════════════════════════════════════════════════
# Google Sheets Webhook
# ──────────────────────────────────────────────────────────────────
# Deploy a Google Apps Script Web App and paste its URL here.
# See: docs/google_apps_script.js for the Apps Script code.
# ══════════════════════════════════════════════════════════════════
GOOGLE_SHEET_WEBHOOK_URL   = os.environ.get("GOOGLE_SHEET_WEBHOOK_URL", "")