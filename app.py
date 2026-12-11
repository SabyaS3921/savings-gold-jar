import os
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Gemini client — initialised once at startup (None if key is missing)
# ---------------------------------------------------------------------------
_gemini_client = None
_GEMINI_MODEL = "gemini-2.0-flash"

def _get_gemini_client():
    global _gemini_client
    if _gemini_client is not None:
        return _gemini_client
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    try:
        from google import genai
        _gemini_client = genai.Client(api_key=api_key)
    except Exception:
        _gemini_client = None
    return _gemini_client


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/ai-advice", methods=["POST"])
def ai_advice():
    """
    Accepts goal details and returns personalised saving advice from Gemini.
    The API key is never sent to the client.
    """
    data = request.get_json(silent=True) or {}

    goal_name       = str(data.get("goal_name", "")).strip()[:100]
    target_amount   = data.get("target_amount")
    current_savings = data.get("current_savings")
    target_date     = str(data.get("target_date", "")).strip()[:20]
    monthly_budget  = data.get("monthly_budget")  # optional

    # --- basic validation ---
    if not goal_name:
        return jsonify({"error": "Goal name is required."}), 400
    try:
        target_amount   = float(target_amount)
        current_savings = float(current_savings)
        if target_amount <= 0 or current_savings < 0:
            raise ValueError()
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid amount values."}), 400

    client = _get_gemini_client()
    if client is None:
        return jsonify({
            "error": (
                "AI Advisor is unavailable. "
                "Add your GEMINI_API_KEY to the .env file and restart the server."
            )
        }), 503

    remaining = target_amount - current_savings
    budget_line = (
        f"Monthly savings budget: ₹{monthly_budget:,.0f}"
        if monthly_budget else "No monthly budget specified."
    )

    prompt = f"""You are a friendly and practical personal finance advisor helping an Indian user with their savings goal.

Goal details:
- Goal name: {goal_name}
- Target amount: ₹{target_amount:,.0f}
- Current savings: ₹{current_savings:,.0f}
- Amount remaining: ₹{remaining:,.0f}
- Target date: {target_date if target_date else "Not specified"}
- {budget_line}

Please provide:
1. A brief encouraging assessment (2–3 sentences).
2. 4–5 specific, actionable saving tips tailored to this goal and the Indian context (UPI cashback, SIPs, recurring deposits, etc.).
3. A simple monthly savings plan showing how much to save per month to reach the goal on time.

Keep the tone warm, concise, and practical. Use ₹ for currency. Format with clear headings."""

    try:
        response = client.models.generate_content(
            model=_GEMINI_MODEL,
            contents=prompt,
        )
        advice_text = response.text
    except Exception as exc:
        # Log server-side only — never leak the key or internal details
        app.logger.error("Gemini API error: %s", type(exc).__name__)
        return jsonify({
            "error": (
                "The AI Advisor is temporarily unavailable. "
                "Please try again in a moment."
            )
        }), 502

    return jsonify({"advice": advice_text})


if __name__ == "__main__":
    app.run(debug=True)
