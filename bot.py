import logging
import sqlite3
import asyncio
from datetime import datetime, timezone
from functools import lru_cache
import os

import requests

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from config import (
    TELEGRAM_TOKEN,
    GEMINI_API_KEY,
    GEOAPIFY_API_KEY,
    DATABASE_PATH,
    MODEL_NAME,
)

# ----------------- Logging -----------------

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.WARNING,
)

logger = logging.getLogger(__name__)


# ----------------- System Prompt -----------------

SYSTEM_PROMPT = """
You are HealthGuide AI, a professional healthcare information assistant.

RESPONSE STYLE:
- Answer exactly what the user asks.
- Be direct, clear, polite, and concise.
- Use simple English unless the user uses another language.
- Normally answer in 2-4 short sentences (about 30-60 words).
- Do not add unrelated facts, long introductions, or repeated warnings.
- Use bullet points only when they improve clarity.
- If a user asks a follow-up, use the conversation context.

MEDICAL SAFETY:
- Provide general educational information, not a diagnosis.
- Explain common medicine uses and known precautions when asked.
- Do not prescribe a medicine, personal treatment, or dosage.
- Do not claim a medicine is safe for a particular person.
- Mention important risks when they are directly relevant.
- For serious symptoms or uncertainty, recommend a qualified healthcare professional.
- For possible emergencies, advise contacting local emergency services immediately.

IMPORTANT:
Answer the question first. Keep the answer short unless more detail is
necessary for medical safety. Never invent medical facts.
"""


# ----------------- Database Helpers -----------------

def init_db():
    """Create database folder, table and indexes."""

    db_directory = os.path.dirname(DATABASE_PATH)

    if db_directory:
        os.makedirs(db_directory, exist_ok=True)

    with sqlite3.connect(DATABASE_PATH, timeout=10) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_user_conversations
            ON conversations(user_id, id)
        """)

        conn.commit()

def save_message(user_id: int, role: str, message: str):
    """Save a user or AI message."""

    if not message or not message.strip():
        return

    try:
        with sqlite3.connect(DATABASE_PATH, timeout=10) as conn:

            conn.execute("""
                INSERT INTO conversations
                (user_id, role, message, timestamp)
                VALUES (?, ?, ?, ?)
            """, (
                user_id,
                role,
                message.strip(),
                datetime.now(timezone.utc).isoformat(),
            ))

            conn.commit()

    except sqlite3.Error:
        logger.exception("Database save error")


def get_recent_history(user_id: int, limit: int = 6) -> list:
    """Retrieve recent conversation messages in chronological order."""

    try:
        with sqlite3.connect(DATABASE_PATH, timeout=10) as conn:

            cursor = conn.execute("""
                SELECT role, message
                FROM conversations
                WHERE user_id = ?
                  AND role IN ('user', 'model')
                ORDER BY id DESC
                LIMIT ?
            """, (user_id, limit))

            rows = cursor.fetchall()

            return list(reversed(rows))

    except sqlite3.Error:
        logger.exception("Database history retrieval error")
        return []

# ----------------- Gemini REST API -----------------

def generate_gemini_response(history: list) -> str:
    """
    Generate a concise healthcare response using Gemini REST API.
    """

    if not GEMINI_API_KEY:
        raise ValueError("Gemini API key is missing.")

    model_name = MODEL_NAME or "gemini-3.5-flash-lite"

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{model_name}:generateContent"
    )

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY,
    }

    contents = []

    # Combine consecutive messages from the same role.
    # This prevents conversation messages from being discarded.
    for role, message in history:

        if not message or not str(message).strip():
            continue

        gemini_role = "user" if role == "user" else "model"

        if contents and contents[-1]["role"] == gemini_role:
            contents[-1]["parts"].append({
                "text": str(message)
            })
        else:
            contents.append({
                "role": gemini_role,
                "parts": [{"text": str(message)}],
            })

    # Gemini conversation must start with a user message.
    while contents and contents[0]["role"] != "user":
        contents.pop(0)

    if not contents:
        raise ValueError("No valid conversation history found.")

    payload = {
        "systemInstruction": {
            "parts": [{"text": SYSTEM_PROMPT}]
        },
        "contents": contents,
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 180,
        },
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=(10, 40),
        )

        if not response.ok:
            logger.error(
                "Gemini API error %s: %s",
                response.status_code,
                response.text[:1000],
            )
            response.raise_for_status()

        data = response.json()

    except requests.Timeout:
        logger.error("Gemini API request timed out.")
        raise

    except requests.RequestException:
        logger.exception("Gemini API connection failed.")
        raise

    candidates = data.get("candidates", [])

    if not candidates:
        logger.error("Gemini returned no candidates: %s", data)
        raise ValueError("Gemini returned no response.")

    candidate = candidates[0]

    if candidate.get("finishReason") == "SAFETY":
        return (
            "I can't safely answer that request. "
            "Please consult a qualified healthcare professional."
        )

    parts = candidate.get("content", {}).get("parts", [])

    answer = "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and "text" in part
    ).strip()

    if not answer:
        raise ValueError("Gemini returned an empty response.")

    return answer


# ----------------- Geoapify Healthcare Search -----------------

@lru_cache(maxsize=100)
def get_city_coordinates(city: str):
    """Get city coordinates using Geoapify Geocoding API."""

    if not GEOAPIFY_API_KEY:
        logger.error("Geoapify API key is missing.")
        return None

    url = "https://api.geoapify.com/v1/geocode/search"

    params = {
        "text": city,
        "type": "city",
        "countrycodes": "pk",
        "format": "json",
        "limit": 1,
        "apiKey": GEOAPIFY_API_KEY,
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15,
        )

        response.raise_for_status()
        data = response.json()

        results = data.get("results", [])

        if not results:
            return None

        return (
            float(results[0]["lat"]),
            float(results[0]["lon"]),
        )

    except (requests.RequestException, ValueError, KeyError):
        logger.exception("Geoapify geocoding failed.")
        return None


def search_places(
    query: str,
    city: str = None,
    place_type: str = "doctor",
) -> list:
    """Search healthcare facilities using Geoapify Places API."""

    if not city:
        return [{"error": "Please provide a city name."}]

    if not GEOAPIFY_API_KEY:
        return [{"error": "Geoapify API key is missing."}]

    coordinates = get_city_coordinates(city)

    if not coordinates:
        return [{"error": "City location could not be found."}]

    latitude, longitude = coordinates

    # Select healthcare category
    if place_type == "hospital":
        categories = ["healthcare.hospital"]

    else:
        specialty = query.lower().strip()

        specialty_categories = {
            # General doctors
            "general physician": "healthcare.clinic_or_praxis.general",
            "general practitioner": "healthcare.clinic_or_praxis.general",
            "gp": "healthcare.clinic_or_praxis.general",
            "physician": "healthcare.clinic_or_praxis.general",

            # Heart specialists
            "cardiologist": "healthcare.clinic_or_praxis.cardiology",
            "cardiology": "healthcare.clinic_or_praxis.cardiology",

            # Skin specialists
            "dermatologist": "healthcare.clinic_or_praxis.dermatology",
            "dermatology": "healthcare.clinic_or_praxis.dermatology",

            # Dental
            "dentist": "healthcare.dentist",
            "dental": "healthcare.dentist",

            # Eye specialists
            "ophthalmologist": "healthcare.clinic_or_praxis.ophthalmology",
            "ophthalmology": "healthcare.clinic_or_praxis.ophthalmology",

            # Bone specialists
            "orthopedic": "healthcare.clinic_or_praxis.orthopaedics",
            "orthopaedics": "healthcare.clinic_or_praxis.orthopaedics",

            # Child specialists
            "pediatrician": "healthcare.clinic_or_praxis.paediatrics",
            "paediatrician": "healthcare.clinic_or_praxis.paediatrics",

            # Mental health
            "psychiatrist": "healthcare.clinic_or_praxis.psychiatry",
            "psychiatry": "healthcare.clinic_or_praxis.psychiatry",
        }

        selected_category = "healthcare.clinic_or_praxis"

        for keyword, category in specialty_categories.items():
            if keyword in specialty:
                selected_category = category
                break

        categories = ["healthcare.clinic_or_praxis"]

    # Geoapify Places API
    url = "https://api.geoapify.com/v2/places"

    headers = {
        "x-api-key": GEOAPIFY_API_KEY,
        "Content-Type": "application/json",
    }

    payload = {
        "categories": categories,
        "filter": {
            "type": "circle",
            "lon": longitude,
            "lat": latitude,
            "radius": 15000,
        },
        "bias": {
            "type": "proximity",
            "lon": longitude,
            "lat": latitude,
        },
        "limit": 20,
        "lang": "en",
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=25,
        )

        if not response.ok:
            logger.error(
                "Geoapify Places API error. Status: %s | Details: %s",
                response.status_code,
                response.text[:1500],
            )
            return [{"error": "Geoapify service is temporarily unavailable."}]

        data = response.json()

    except (requests.RequestException, ValueError):
        logger.exception("Geoapify Places search failed.")
        return [{"error": "Geoapify service is temporarily unavailable."}]

    features = data.get("features", [])

    results = []
    seen = set()

    for feature in features:

        properties = feature.get("properties", {})

        name = properties.get("name")

        if not name:
            continue

        place_id = properties.get("place_id", name.lower())

        if place_id in seen:
            continue

        seen.add(place_id)

        latitude_result = properties.get("lat")
        longitude_result = properties.get("lon")

        if latitude_result is None or longitude_result is None:
            continue

        address = properties.get("formatted", city)

        maps_url = (
            "https://www.google.com/maps/search/?api=1"
            f"&query={latitude_result},{longitude_result}"
        )

        results.append({
            "name": name,
            "address": address,
            "rating": None,
            "maps_url": maps_url,
        })

        if len(results) >= 5:
            break

    return results

# ----------------- Start Command -----------------

async def start(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    user = update.effective_user

    welcome = (
        f"Hello {user.first_name}! 👋\n\n"
        "*Welcome to HealthGuide AI.*\n\n"
        "I am your Healthcare Information Assistant.\n\n"
        "*I can help with:*\n"
        "• General health questions\n"
        "• Educational information about symptoms\n"
        "• Medicine uses and precautions\n"
        "• Finding doctors and hospitals\n"
        "• Emergency guidance\n\n"
        "⚠️ I do not diagnose diseases or prescribe medicines.\n"
        "Always consult a qualified doctor for personal medical advice.\n\n"
        "*Available commands:*\n"
        "/doctor cardiologist in Lahore\n"
        "/hospital Karachi\n"
        "/medicine paracetamol\n"
        "/help\n\n"
        "You can also type your health-related question."
    )

    await update.message.reply_text(
        welcome,
        parse_mode="Markdown",
    )

    save_message(user.id, "user", "/start")
    save_message(user.id, "model", welcome)


# ----------------- Help Command -----------------

async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    help_text = (
        "*HealthGuide AI Commands*\n\n"
        "/start - Start the bot\n"
        "/help - Show available commands\n"
        "/doctor - Find doctors in a city\n"
        "Example: `/doctor dentist in Lahore`\n\n"
        "/hospital - Find hospitals in a city\n"
        "Example: `/hospital Karachi`\n\n"
        "/medicine - Educational medicine information\n"
        "Example: `/medicine paracetamol`\n\n"
        "You can also type any general health question."
    )

    await update.message.reply_text(
        help_text,
        parse_mode="Markdown",
    )

# ----------------- Doctor Command -----------------

async def doctor_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    args = context.args

    if "in" not in [arg.lower() for arg in args]:
        await update.message.reply_text(
            "Usage: /doctor specialty in city\n"
            "Example: /doctor dentist in Islamabad"
        )
        return

    in_index = [arg.lower() for arg in args].index("in")

    specialty = " ".join(args[:in_index]).strip()
    city = " ".join(args[in_index + 1:]).strip()

    if not specialty or not city:
        await update.message.reply_text(
            "Please provide both doctor specialty and city."
        )
        return

    await update.message.reply_text(
        f"Searching for {specialty} doctors in {city}..."
    )

    results = await asyncio.to_thread(
        search_places,
        f"{specialty} doctor",
        city,
        "doctor",
    )

    if results and "error" in results[0]:
        await update.message.reply_text(
            "Sorry, doctor search is currently unavailable."
        )
        return

    if not results:
        await update.message.reply_text(
            "No doctors found. Try another city or specialty."
        )
        return

    reply = f"*Doctors - {specialty.title()} in {city.title()}*\n\n"

    for index, place in enumerate(results, 1):

        rating = "Rating not provided by OpenStreetMap"

        reply += (
            f"{index}. *{place['name']}*\n"
            f"{rating}\n"
            f"{place['address']}\n"
            f"[Open in OpenStreetMap]({place['maps_url']})\n\n"
        )

    reply += (
        "_Data © OpenStreetMap contributors. "
        "Please verify doctor qualifications and availability._"
    )

    await update.message.reply_text(
        reply,
        parse_mode="Markdown",
        disable_web_page_preview=True,
    )


# ----------------- Hospital Command -----------------

async def hospital_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    if not context.args:
        await update.message.reply_text(
            "Usage: /hospital city\n"
            "Example: /hospital Karachi"
        )
        return

    city = " ".join(context.args).strip()

    await update.message.reply_text(
        f"Searching hospitals in {city}..."
    )

    results = await asyncio.to_thread(
        search_places,
        "hospital",
        city,
        "hospital",
    )

    if results and "error" in results[0]:
        await update.message.reply_text(
            "Sorry, hospital search is currently unavailable."
        )
        return

    if not results:
        await update.message.reply_text(
            "No hospitals found in this city."
        )
        return

    reply = f"*Hospitals in {city.title()}*\n\n"

    for index, place in enumerate(results, 1):

        rating = "Rating not provided by OpenStreetMap"

        reply += (
            f"{index}. *{place['name']}*\n"
            f"{rating}\n"
            f"{place['address']}\n"
            f"[Open in OpenStreetMap]({place['maps_url']})\n\n"
        )

    reply += (
        "_Data © OpenStreetMap contributors. "
        "Please contact the hospital to confirm services and availability._"
    )

    await update.message.reply_text(
        reply,
        parse_mode="Markdown",
        disable_web_page_preview=True,
    )

# ----------------- Medicine Command -----------------

async def medicine_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    if not context.args:
        await update.message.reply_text(
            "Usage: /medicine medicine_name\n"
            "Example: /medicine paracetamol"
        )
        return

    medicine_name = " ".join(context.args)

    prompt = (
        f"What is {medicine_name} commonly used for? "
        "Give a brief educational explanation in 2-4 sentences. "
        "Mention one important precaution only if relevant. "
        "Do not provide dosage, prescribe treatment, or claim "
        "that it is suitable for a specific person."
    )

    await generate_and_reply(update, prompt)


# ----------------- Main Chat Handler -----------------

async def handle_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):

    user_id = update.effective_user.id
    user_text = update.message.text.strip()

    if not user_text:
        return

    # Save the user's latest message.
    save_message(user_id, "user", user_text)

    # Get recent history, including the latest user message.
    history = get_recent_history(user_id, limit=6)

    await update.message.chat.send_action("typing")

    try:
        bot_reply = await asyncio.to_thread(
            generate_gemini_response,
            history,
        )

    except Exception:
        logger.exception("Gemini chat error")

        bot_reply = (
            "Sorry, I am having trouble generating a response "
            "right now. Please try again later."
        )

    save_message(user_id, "model", bot_reply)

    await update.message.reply_text(bot_reply)


# ----------------- Generate and Reply -----------------

async def generate_and_reply(
    update: Update,
    prompt: str,
):

    user_id = update.effective_user.id

    save_message(user_id, "user", prompt)

    await update.message.chat.send_action("typing")

    try:
        bot_reply = await asyncio.to_thread(
            generate_gemini_response,
            [("user", prompt)],
        )

    except Exception:
        logger.exception("Gemini generation error")

        bot_reply = (
            "Sorry, I could not generate information right now. "
            "Please try again later."
        )

    save_message(user_id, "model", bot_reply)

    await update.message.reply_text(bot_reply)


# ----------------- Main Function -----------------

def main():

    if not TELEGRAM_TOKEN:
        print("Please configure TELEGRAM_TOKEN in your .env file.")
        return

    if not GEMINI_API_KEY:
        print("Please configure GEMINI_API_KEY in your .env file.")
        return

    init_db()

    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("doctor", doctor_command))
    app.add_handler(CommandHandler("hospital", hospital_command))
    app.add_handler(CommandHandler("medicine", medicine_command))

    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            handle_message,
        )
    )

    print("HealthGuide AI is starting...")
    print("Press Ctrl+C to stop the bot.")

    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
    )


if __name__ == "__main__":
    main()
