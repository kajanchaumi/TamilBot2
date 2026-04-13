"""
app.py  -  Cyber Mitra v3
-----------------------------------------------------------------
New in v3 over v2:
  * Email OTP verification on registration  (/auth/verify_otp)
  * Per-message star rating 1-5             (/rate_message)
  * Profile settings update                 (/profile/update)
  * Quick Feedback page                     (/feedback)
  * Google Sheets feedback submission       (/submit_feedback)
  * /get now returns JSON {html, message_id} instead of raw HTML

New in v3.1 (current):
  * Greeting fast-path in pipeline (no LLM for hi/bye/thanks)
  * Tamil TTS audio returned in /get response  (audio_path)
  * Per-response improvement feedback         (/submit_response_feedback)

Routes
------
  GET  /                    -> redirect -> /chat or /login
  GET  /login               -> login / register page
  POST /auth/login          -> verify credentials, store JWT in session
  POST /auth/register       -> create account (sends OTP email)
  POST /auth/verify_otp     -> verify email OTP and log user in
  POST /auth/logout         -> clear session
  GET  /chat                -> 3-panel chat UI  [login required]
  POST /get                 -> RAG chat endpoint [login required]
  POST /get_guided          -> guided-flow save  [login required]
  POST /rate_message        -> save star rating for a chat turn
  POST /submit_response_feedback -> save user-suggested improvement
  GET  /profile             -> profile settings page data
  POST /profile/update      -> update display name or password
  GET  /feedback            -> quick feedback page
  POST /submit_feedback     -> forward feedback to Google Sheets
  GET  /get_conversation    -> session history JSON
  GET  /history_data        -> full DB history (paginated)
  GET  /memory_stats        -> debug
  POST /clear_conversation  -> wipe session + optional DB session
  GET  /download_report     -> .txt report
-----------------------------------------------------------------
"""

import json
import logging
import os
import uuid
from datetime import datetime
from functools import wraps
from io import BytesIO
from typing import Optional

import requests as http_requests
from dotenv import load_dotenv
from flask import (Flask, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from supabase import create_client, Client

from config import (
    FLASK_HOST, FLASK_PORT, FLASK_SECRET_KEY,
    GOOGLE_SHEET_WEBHOOK_URL,
    HUGGINGFACEHUB_API_TOKEN, LLM_MAX_NEW_TOKENS,
    LLM_REPO_ID, LLM_TEMPERATURE,
    PINECONE_API_KEY,           # ADDED - needed for direct Pinecone upsert
    PINECONE_INDEX_NAME,
    SUPABASE_URL, SUPABASE_SERVICE_KEY,
)
from src.helper   import download_hugging_face_embeddings
from src.memory   import ChatMemory
from src.pipeline import RAGPipeline
from src.retriever import build_retriever

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# ADDED: Direct Pinecone client for feedback upsert (does not affect retriever)
from pinecone import Pinecone as PineconeClient

# -----------------------------------------------------------------
# Logging
# -----------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------
# Flask + Supabase
# -----------------------------------------------------------------
load_dotenv()
app            = Flask(__name__)
app.secret_key = FLASK_SECRET_KEY

# Use service-role key on server (bypasses RLS for inserts/selects)
supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

# -----------------------------------------------------------------
# Auth helpers
# -----------------------------------------------------------------

def login_required(f):
    """For PAGE routes - redirects unauthenticated users to /login."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


def api_login_required(f):
    """
    For JSON API routes - returns 401 JSON instead of an HTML redirect.

    The JS fetch() checks for 401 and shows a proper 'session expired'
    message rather than crashing with 'Network error' on non-JSON HTML.
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_id"):
            logger.warning("API call without session: %s", request.path)
            return jsonify({
                "error"   : "Session expired. Please log in again.",
                "redirect": "/login",
            }), 401
        return f(*args, **kwargs)
    return decorated


def current_user_id() -> str:
    return session.get("user_id", "")


def current_user_email() -> str:
    return session.get("user_email", "")


def current_user_name() -> str:
    return session.get("user_name", "")


# -----------------------------------------------------------------
# RAG pipeline (initialised once at startup)
# -----------------------------------------------------------------
logger.info("Loading embeddings ...")
embeddings = download_hugging_face_embeddings()

logger.info("Building retriever ...")
retriever = build_retriever(
    index_name=PINECONE_INDEX_NAME,
    embeddings=embeddings,
    top_k_per_ns=3,
    namespaces=None,
)

_hf_endpoint = HuggingFaceEndpoint(
    repo_id=LLM_REPO_ID,
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    temperature=LLM_TEMPERATURE,
    max_new_tokens=LLM_MAX_NEW_TOKENS,
)
llm = ChatHuggingFace(llm=_hf_endpoint)
logger.info("LLM ready  (%s)", LLM_REPO_ID)

_shared_pipeline = RAGPipeline(retriever=retriever, llm=llm)
logger.info("RAGPipeline ready.")

# ADDED: Direct Pinecone index handle for feedback upsert.
# This reuses the same index (PINECONE_INDEX_NAME) that the retriever already
# points to — no new index is created. Only the write path (upsert) is new.
_pc_client = PineconeClient(api_key=PINECONE_API_KEY)
_pc_index  = _pc_client.Index(PINECONE_INDEX_NAME)
logger.info("Pinecone direct index handle ready (%s).", PINECONE_INDEX_NAME)


# -----------------------------------------------------------------
# Session memory helpers
# -----------------------------------------------------------------

def _get_session_memory() -> ChatMemory:
    mem = ChatMemory()
    if "memory_state" in session:
        mem.from_dict(session["memory_state"])
    return mem


def _save_session_memory(mem: ChatMemory) -> None:
    session["memory_state"] = mem.to_dict()
    session.modified = True


def _get_conversation_log() -> list:
    return session.get("conversation", [])


def _append_to_conversation_log(entry: dict) -> None:
    if "conversation" not in session:
        session["conversation"] = []
    session["conversation"].append(entry)
    session.modified = True


def _ensure_session_id() -> str:
    if "chat_session_id" not in session:
        session["chat_session_id"] = str(uuid.uuid4())
        session.modified = True
    return session["chat_session_id"]


# -----------------------------------------------------------------
# Supabase DB helpers
# -----------------------------------------------------------------

def _save_turn_to_db(entry: dict, mode: str = "rag") -> Optional[int]:
    """
    Insert one conversation turn into Supabase chat_history.
    Returns the new row ID or None on failure.
    """
    payload = {
        "user_id"      : current_user_id(),
        "session_id"   : _ensure_session_id(),
        "question"     : entry.get("question", ""),
        "answer"       : entry.get("answer", ""),
        "english_query": entry.get("english_query", ""),
        "detected_lang": entry.get("detected_lang", "unknown"),
        "sources"      : entry.get("sources", []),
        "blocked"      : entry.get("blocked", False),
        "block_reason" : entry.get("block_reason"),
        "mode"         : mode,
    }
    logger.info("[DB] Inserting turn - user=%s  mode=%s  q='%s'",
                payload["user_id"][:8], mode, payload["question"][:60])
    try:
        result = supabase.table("chat_history").insert(payload).execute()
        if result.data:
            row_id = result.data[0].get("id")
            logger.info("[DB] Insert OK - id=%s", row_id)
            return row_id
        logger.warning("[DB] Insert returned no data: %s", result)
        return None
    except Exception as exc:
        logger.error("[DB] Insert FAILED: %s", exc, exc_info=True)
        return None


def _fetch_history_from_db(limit: int = 100, offset: int = 0) -> list:
    try:
        resp = (
            supabase.table("chat_history")
            .select("*")
            .eq("user_id", current_user_id())
            .order("created_at", desc=True)
            .range(offset, offset + limit - 1)
            .execute()
        )
        return resp.data or []
    except Exception as exc:
        logger.warning("DB fetch failed: %s", exc)
        return []


# =================================================================
# Auth routes
# =================================================================

@app.route("/")
def index():
    if session.get("user_id"):
        return redirect(url_for("chat_page"))
    return redirect(url_for("login_page"))


@app.route("/login")
def login_page():
    if session.get("user_id"):
        return redirect(url_for("chat_page"))
    return render_template("login.html")


@app.route("/auth/login", methods=["POST"])
def auth_login():
    data  = request.get_json(silent=True) or {}
    email = data.get("email", "").strip().lower()
    pwd   = data.get("password", "")

    if not email or not pwd:
        return jsonify({"error": "Email and password are required."}), 400

    try:
        resp = supabase.auth.sign_in_with_password(
            {"email": email, "password": pwd}
        )
        user = resp.user
        session["user_id"]    = str(user.id)
        session["user_email"] = user.email
        session["user_name"]  = (user.user_metadata or {}).get("display_name", "")
        session.permanent     = True
        return jsonify({"status": "ok", "email": user.email})
    except Exception as exc:
        logger.warning("Login failed for %s: %s", email, exc)
        return jsonify({"error": "Invalid email or password."}), 401


@app.route("/auth/register", methods=["POST"])
def auth_register():
    data  = request.get_json(silent=True) or {}
    email = data.get("email", "").strip().lower()
    pwd   = data.get("password", "")

    if not email or not pwd:
        return jsonify({"error": "Email and password are required."}), 400
    if len(pwd) < 8:
        return jsonify({"error": "Password must be at least 8 characters."}), 400

    try:
        resp = supabase.auth.sign_up({"email": email, "password": pwd})
        user = resp.user
        if user and user.confirmed_at:
            session["user_id"]    = str(user.id)
            session["user_email"] = user.email
            session["user_name"]  = ""
            return jsonify({"status": "ok", "email": user.email})
        return jsonify({
            "status" : "confirm_email",
            "email"  : email,
            "message": "A verification code has been sent to your email.",
        })
    except Exception as exc:
        logger.warning("Register failed: %s", exc)
        return jsonify({"error": str(exc)}), 400


@app.route("/auth/verify_otp", methods=["POST"])
def auth_verify_otp():
    """
    Verify the 6-digit OTP sent by Supabase after sign-up.
    Requires Supabase project to be configured with OTP (not magic link).
    Dashboard -> Authentication -> Email -> Enable OTP.
    """
    data  = request.get_json(silent=True) or {}
    email = data.get("email", "").strip().lower()
    token = data.get("token", "").strip()

    if not email or not token:
        return jsonify({"error": "Email and OTP code are required."}), 400

    try:
        resp = supabase.auth.verify_otp({
            "email": email,
            "token": token,
            "type" : "signup",
        })
        user = resp.user
        if not user:
            return jsonify({"error": "Invalid or expired OTP."}), 401

        session["user_id"]    = str(user.id)
        session["user_email"] = user.email
        session["user_name"]  = (user.user_metadata or {}).get("display_name", "")
        session.permanent     = True
        return jsonify({"status": "ok", "email": user.email})
    except Exception as exc:
        logger.warning("OTP verification failed: %s", exc)
        return jsonify({"error": "Invalid or expired verification code."}), 401


@app.route("/auth/logout", methods=["POST"])
def auth_logout():
    session.clear()
    return jsonify({"status": "ok"})


# =================================================================
# Profile routes
# =================================================================

@app.route("/profile", methods=["GET"])
@api_login_required
def get_profile():
    """Return current user profile info as JSON."""
    return jsonify({
        "email"       : current_user_email(),
        "display_name": current_user_name(),
    })


@app.route("/profile/update", methods=["POST"])
@api_login_required
def update_profile():
    """
    Update display name and/or password.
    Body: {display_name?, new_password?, current_password?}
    """
    data         = request.get_json(silent=True) or {}
    display_name = data.get("display_name", "").strip()
    new_password = data.get("new_password", "").strip()

    try:
        updates = {}
        if display_name:
            updates["data"] = {"display_name": display_name}
        if new_password:
            if len(new_password) < 8:
                return jsonify({"error": "Password must be at least 8 characters."}), 400
            updates["password"] = new_password

        if not updates:
            return jsonify({"error": "Nothing to update."}), 400

        supabase.auth.admin.update_user_by_id(
            current_user_id(),
            updates,
        )

        if display_name:
            session["user_name"] = display_name
            session.modified = True

        return jsonify({"status": "ok", "message": "Profile updated successfully."})
    except Exception as exc:
        logger.warning("Profile update failed: %s", exc)
        return jsonify({"error": str(exc)}), 400


# =================================================================
# Main chat page
# =================================================================

@app.route("/chat")
@login_required
def chat_page():
    return render_template("chat.html",
                           user_email=current_user_email(),
                           user_name=current_user_name())


# =================================================================
# Chat endpoint  (RAG mode)
# =================================================================

@app.route("/get", methods=["GET", "POST"])
@api_login_required
def chat():
    try:
        msg         = request.form.get("msg", "").strip()
        target_lang = request.form.get("target_lang", "ta").strip() or "ta"
        if not msg:
            return jsonify({"html": "<p>கேள்வி காலியாக உள்ளது.</p>", "message_id": None})

        logger.info("-- RAG QUERY -- lang=%s  '%s'", target_lang, msg[:100])

        mem = _get_session_memory()
        _shared_pipeline.memory = mem
        result = _shared_pipeline.run(msg, target_lang=target_lang)
        _save_session_memory(_shared_pipeline.memory)

        entry = {
            "timestamp"    : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question"     : msg,
            "english_query": result.get("english_query", ""),
            "detected_lang": result.get("detected_lang", "unknown"),
            "answer"       : result["plain"],
            "sources"      : result["sources"],
            "blocked"      : result.get("blocked", False),
            "block_reason" : result.get("block_reason"),
        }
        _append_to_conversation_log(entry)
        message_id = _save_turn_to_db(entry, mode="rag")

        # English translation for the toggle button
        # Only generate when the answer was translated away from English.
        english_html = None
        if target_lang not in ("en", "tan", "sin"):
            raw_en = result.get("english_answer", "").strip()
            if raw_en:
                try:
                    from src.formatter import format_answer_html
                    english_html = format_answer_html(raw_en)
                except Exception as fmt_exc:
                    logger.warning("english_html formatting failed: %s", fmt_exc)

        return jsonify({
            "html"            : result["html"],
            "message_id"      : message_id,
            "guided_category" : result.get("guided_category"),
            "english_html"    : english_html,
            "audio_path"      : result.get("audio_path"),         # ADDED
            "feedback_enabled": result.get("feedback_enabled", True),  # ADDED
        })

    except Exception as exc:
        logger.exception("Unhandled error in /get: %s", exc)
        error_html = (
            "<div style='color:#c62828;background:#ffebee;padding:12px;"
            "border-radius:6px;'>"
            "மன்னிக்கவும், ஒரு பிழை ஏற்பட்டது.<br>"
            f"<small style='color:#888;'>Error: {exc}</small></div>"
        )
        return jsonify({"html": error_html, "message_id": None})


# =================================================================
# Rating endpoint
# =================================================================

@app.route("/rate_message", methods=["POST"])
@api_login_required
def rate_message():
    """Save a 1-5 star rating for a chat_history row."""
    data       = request.get_json(silent=True) or {}
    message_id = data.get("message_id")
    rating     = data.get("rating")

    if not message_id or rating not in [1, 2, 3, 4, 5]:
        return jsonify({"error": "Invalid message_id or rating."}), 400

    try:
        supabase.table("chat_history").update({"rating": rating}).eq(
            "id", message_id
        ).eq("user_id", current_user_id()).execute()

        # ADDED: For ratings 4 or 5, store the Q&A pair in Pinecone.
        # Ratings 1-3 are ignored (no Pinecone write).
        if rating in [4, 5]:
            try:
                # Fetch the original question and answer from Supabase
                row = supabase.table("chat_history").select(
                    "question, answer"
                ).eq("id", message_id).single().execute()

                if row.data:
                    namespace = f"userdata-{rating}"   # "userdata-4" or "userdata-5"
                    send_to_pinecone(
                        query     = row.data.get("question", ""),
                        response  = row.data.get("answer",   ""),
                        namespace = namespace,
                        rating    = rating,
                    )
            except Exception as exc:
                # Non-fatal: rating is already saved; Pinecone failure must not block response
                logger.warning("[Rating] Pinecone upsert skipped (non-fatal): %s", exc)

        return jsonify({"status": "ok"})
    except Exception as exc:
        logger.warning("Rating update failed: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ADDED: Helper — embed and upsert a high-rated Q&A pair into Pinecone.
def send_to_pinecone(query: str, response: str, namespace: str, rating: int) -> None:
    """
    ADDED: Upsert a 4- or 5-star rated user Q&A pair into Pinecone.

    Design decisions
    ----------------
    * Uses the EXISTING `embeddings` object (HuggingFace multilingual-e5-large,
      1024-dim) — no new model is introduced.
    * Writes to the EXISTING index (_pc_index) in a dedicated namespace
      ("userdata-4" or "userdata-5") so retrieval namespaces are untouched.
    * Metadata schema matches the existing retrieval schema so these vectors
      are immediately compatible when retrieval is extended later.
    * Failures are caught and logged; they never affect the user response.

    Parameters
    ----------
    query     : The user's original question (any language).
    response  : The bot's plain-text answer.
    namespace : "userdata-4" or "userdata-5".
    rating    : 4 or 5 (stored in metadata for future filtering).
    """
    try:
        # 1. Combine query + response into a single embeddable text block
        combined_text = f"User: {query}\nAnswer: {response}"

        # 2. Embed using the EXISTING model (same 1024-dim as the index)
        vector = embeddings.embed_query(combined_text)

        # 3. Build a collision-resistant unique ID
        unique_id = (
            f"feedback-{rating}-"
            f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-"
            f"{uuid.uuid4().hex[:10]}"
        )

        # 4. Metadata — compatible with existing retrieval schema
        metadata = {
            "query"    : query[:1000],          # guard against oversized metadata
            "response" : response[:2000],
            "rating"   : rating,
            "source"   : "user_feedback",
            "timestamp": datetime.utcnow().isoformat(),
        }

        # 5. Upsert into the existing index under the feedback namespace
        _pc_index.upsert(
            vectors=[{
                "id"      : unique_id,
                "values"  : vector,
                "metadata": metadata,
            }],
            namespace=namespace,
        )
        logger.info(
            "[Pinecone] Feedback upserted — id=%s  ns=%s  rating=%s",
            unique_id, namespace, rating,
        )

    except Exception as exc:
        logger.warning("[Pinecone] send_to_pinecone failed (non-fatal): %s", exc)


# =================================================================
# ADDED: Response Feedback - user-suggested improvement endpoint
# =================================================================

@app.route("/submit_response_feedback", methods=["POST"])
@api_login_required
def submit_response_feedback():
    """
    ADDED: Store a user-suggested improvement for a specific bot response.

    Body JSON:
        message_id          : int    - row ID from chat_history (may be null)
        user_query          : str    - the original question
        bot_response        : str    - the bot's plain-text answer
        rating              : int    - 1-5 stars (optional)
        suggested_response  : str    - the user's improved answer

    Storage: Supabase `response_feedback` table.
    Non-blocking: errors are logged but a 200 is still returned so
    the UI never crashes because of a feedback save failure.

    Required Supabase table (run once in SQL editor):
    --------------------------------------------------
    CREATE TABLE IF NOT EXISTS response_feedback (
        id                  BIGSERIAL PRIMARY KEY,
        user_id             UUID         REFERENCES auth.users(id) ON DELETE CASCADE,
        message_id          BIGINT       REFERENCES chat_history(id) ON DELETE SET NULL,
        user_query          TEXT         NOT NULL DEFAULT '',
        bot_response        TEXT         NOT NULL DEFAULT '',
        rating              SMALLINT     CHECK (rating BETWEEN 1 AND 5),
        suggested_response  TEXT         NOT NULL DEFAULT '',
        created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS idx_rf_user    ON response_feedback(user_id);
    CREATE INDEX IF NOT EXISTS idx_rf_message ON response_feedback(message_id);
    --------------------------------------------------
    """
    data = request.get_json(silent=True) or {}
    message_id         = data.get("message_id")
    user_query         = data.get("user_query", "").strip()
    bot_response       = data.get("bot_response", "").strip()
    rating             = data.get("rating")
    suggested_response = data.get("suggested_response", "").strip()

    if not suggested_response:
        return jsonify({"error": "suggested_response is required."}), 400

    payload = {
        "user_id"           : current_user_id(),
        "message_id"        : message_id,
        "user_query"        : user_query[:2000],
        "bot_response"      : bot_response[:4000],
        "rating"            : rating if rating in [1, 2, 3, 4, 5] else None,
        "suggested_response": suggested_response[:4000],
    }

    try:
        supabase.table("response_feedback").insert(payload).execute()
        logger.info("[Feedback] Response feedback saved - user=%s msg=%s",
                    current_user_id()[:8], message_id)
        return jsonify({
            "status" : "ok",
            "message": "நன்றி! உங்கள் பரிந்துரை சேமிக்கப்பட்டது.",
        })
    except Exception as exc:
        logger.warning("[Feedback] response_feedback insert failed (non-fatal): %s", exc)
        # Non-fatal: return OK so UI does not break
        return jsonify({"status": "ok", "message": "நன்றி!"})


# =================================================================
# Guided-flow save endpoint
# =================================================================

@app.route("/get_guided", methods=["POST"])
@api_login_required
def save_guided():
    try:
        data     = request.get_json(silent=True) or {}
        question = data.get("question", "")
        answer   = data.get("answer", "")

        entry = {
            "timestamp"    : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question"     : question,
            "english_query": "",
            "detected_lang": "en",
            "answer"       : answer,
            "sources"      : [],
            "blocked"      : False,
            "block_reason" : None,
        }
        _append_to_conversation_log(entry)
        _save_turn_to_db(entry, mode="guided")
        return jsonify({"status": "ok"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# =================================================================
# Quick Feedback routes
# =================================================================

@app.route("/feedback")
@login_required
def feedback_page():
    return render_template("feedback.html",
                           user_email=current_user_email(),
                           user_name=current_user_name())


@app.route("/submit_feedback", methods=["POST"])
@api_login_required
def submit_feedback():
    """
    Receive feedback JSON and forward it to the Google Sheets webhook
    (Google Apps Script Web App).
    """
    data = request.get_json(silent=True) or {}

    data["user_email"]   = current_user_email()
    data["submitted_at"] = datetime.now().isoformat()

    if GOOGLE_SHEET_WEBHOOK_URL:
        try:
            http_requests.post(
                GOOGLE_SHEET_WEBHOOK_URL,
                json=data,
                timeout=10,
            )
        except Exception as exc:
            logger.warning("Google Sheets webhook failed: %s", exc)

    try:
        supabase.table("feedback").insert({
            "user_id"             : current_user_id(),
            "ease_of_use"         : data.get("ease_of_use"),
            "ui_rating"           : data.get("ui_rating"),
            "understanding"       : data.get("understanding"),
            "response_clarity"    : data.get("response_clarity"),
            "answer_quality"      : data.get("answer_quality"),
            "liked_most"          : data.get("liked_most", ""),
            "improvement_comments": data.get("improvement_comments", ""),
        }).execute()
    except Exception as exc:
        logger.warning("Feedback DB insert failed (non-fatal): %s", exc)

    return jsonify({"status": "ok", "message": "Thank you for your feedback!"})


# =================================================================
# History / utility routes
# =================================================================

@app.route("/get_conversation", methods=["GET"])
@api_login_required
def get_conversation():
    try:
        history = _get_conversation_log()
        return jsonify({"conversation": history, "count": len(history), "status": "ok"})
    except Exception as exc:
        return jsonify({"error": str(exc), "status": "error"}), 500


@app.route("/history")
@login_required
def history_page():
    return render_template("history.html", user_email=current_user_email())


@app.route("/history_data", methods=["GET"])
@api_login_required
def history_data():
    try:
        limit  = int(request.args.get("limit", 50))
        offset = int(request.args.get("offset", 0))
        rows   = _fetch_history_from_db(limit=limit, offset=offset)
        return jsonify({"history": rows, "count": len(rows), "status": "ok"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/memory_stats", methods=["GET"])
@api_login_required
def memory_stats():
    try:
        mem  = _get_session_memory()
        data = mem.to_dict()
        return jsonify({
            "turns_count"  : len(data["turns"]),
            "has_summary"  : bool(data["summary"]),
            "summary_len"  : len(data["summary"]),
            "turns_preview": [
                {"q": t["question"][:60], "lang": t["detected_lang"]}
                for t in data["turns"]
            ],
            "status": "ok",
        })
    except Exception as exc:
        return jsonify({"error": str(exc), "status": "error"}), 500


@app.route("/clear_conversation", methods=["POST"])
@api_login_required
def clear_conversation():
    try:
        session["conversation"]    = []
        session["memory_state"]    = {"turns": [], "summary": ""}
        session["chat_session_id"] = str(uuid.uuid4())
        session.modified = True
        return jsonify({"status": "ok", "message": "Conversation cleared."})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/download_report", methods=["GET"])
@login_required
def download_report():
    try:
        history = _get_conversation_log()
        if not history:
            return "<p style='color:red;'>உரையாடல் இல்லை.</p>", 400
        buf   = BytesIO(_generate_report(history).encode("utf-8"))
        fname = f"cyber_mitra_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        return send_file(buf, as_attachment=True, download_name=fname, mimetype="text/plain")
    except Exception as exc:
        return f"<p style='color:red;'>Report error: {exc}</p>", 500


# -----------------------------------------------------------------
# Report generator
# -----------------------------------------------------------------

def _generate_report(history: list) -> str:
    divider = "=" * 80
    lines   = [
        divider,
        "Cyber காவலன் - உரையாடல் அறிக்கை",
        divider,
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"User      : {current_user_email()}",
        f"Messages  : {len(history)}",
        divider,
    ]
    for i, entry in enumerate(history, 1):
        blocked_tag = "  [BLOCKED]" if entry.get("blocked") else ""
        lines += [
            f"\n[Turn {i}]  {entry['timestamp']}{blocked_tag}",
            "-" * 80,
            f"Language  : {entry.get('detected_lang', 'unknown')}",
            f"Question  : {entry['question']}",
            "",
            "Answer:",
        ]
        for word_run in entry["answer"].split("\n"):
            if len(word_run) <= 80:
                lines.append(word_run)
            else:
                words, line = word_run.split(), ""
                for w in words:
                    if len(line) + len(w) + 1 > 80:
                        lines.append(line.rstrip()); line = ""
                    line += w + " "
                if line.strip():
                    lines.append(line.rstrip())
        lines.append("\n" + divider)

    lines += ["", "End of Report", divider]
    return "\n".join(lines)


# -----------------------------------------------------------------
# if __name__ == "__main__":
#     app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False)

# NEW — hardcode for HuggingFace:
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)



# =================================================================
# Health / debug endpoint  (open - no auth required)
# =================================================================

@app.route("/api/health", methods=["GET"])
def api_health():
    """
    Checks Supabase DB connectivity and session status.
    No authentication required - safe to call from browser or curl.
    """
    result = {
        "db"         : "unknown",
        "db_error"   : None,
        "session"    : "active" if session.get("user_id") else "none",
        "pipeline"   : "ready" if _shared_pipeline else "not_initialized",
        "supabase_url": SUPABASE_URL[:40] + "..." if SUPABASE_URL else "NOT SET",
    }
    try:
        resp = supabase.table("chat_history").select("id", count="exact").limit(1).execute()
        result["db"] = "ok"
        result["db_row_count_sample"] = getattr(resp, "count", "?")
    except Exception as exc:
        result["db"] = "error"
        result["db_error"] = str(exc)
        logger.error("[Health] Supabase ping failed: %s", exc)

    status_code = 200 if result["db"] == "ok" else 500
    return jsonify(result), status_code