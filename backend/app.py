
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os
import unicodedata

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load the trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sentiment_model.pkl")

model = joblib.load(MODEL_PATH)

# Emoji dictionary
emoji_words = {
    "❤️": ("love", 1),
    "😍": ("happy", 1),
    "🥰": ("love", 1),
    "😊": ("happy", 1),
    "😁": ("happy", 1),
    "😂": ("happy", 1),
    "🤣": ("happy", 1),
    "😆": ("happy", 1),
    "👍": ("good", 1),
    "👏": ("excellent", 1),
    "🔥": ("amazing", 1),
    "✨": ("wonderful", 1),
    "💯": ("perfect", 1),
    "😭": ("sad", -1),
    "😢": ("sad", -1),
    "💔": ("heartbroken", -1),
    "😞": ("disappointed", -1),
    "😔": ("unhappy", -1),
    "😡": ("angry", -1),
    "🤬": ("angry", -1),
    "👎": ("bad", -1),
    "😐": ("neutral", 0),
    "😶": ("neutral", 0),
    "😑": ("neutral", 0),
    "😴": ("sleepy", 0),
    "🥱": ("sleepy", 0)
}

# Convert emojis into words
def convert_emojis(text):
    for emoji, (word, score) in sorted(
        emoji_words.items(), key=lambda item: len(item[0]), reverse=True
    ):
        text = text.replace(emoji, " " + word + " ")
    return text

# Check whether input contains emoji characters
def contains_emoji(text):
    return any(
        unicodedata.category(char) in ("So", "Sk")
        for char in text
    )

# Check whether input contains only emojis and symbols
def is_emoji_only(text):
    return not any(char.isalnum() for char in text)

# Predict sentiment
def predict_emoji_sentiment(text):
    score = 0

    for emoji, (word, value) in emoji_words.items():
        score += text.count(emoji) * value

    if score > 0:
        return "positive"
    elif score < 0:
        return "negative"
    else:
        return "neutral"


# Home route
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Sentiment Analysis API is running!"
    })


# Sentiment prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "text" not in data:
            return jsonify({"error": "Please provide text."}), 400

        text = data["text"].strip()

        if not text:
            return jsonify({"error": "Text cannot be empty."}), 400

        # Emoji-only input
        if is_emoji_only(text) and contains_emoji(text):

            recognised = any(emoji in text for emoji in emoji_words)

            if not recognised:
                return jsonify({
                    "error": "Sorry, I could not recognise these emojis. Try common emojis like ❤️ 😍 😭 😡 or 😐."
                }), 400

            prediction = predict_emoji_sentiment(text)

        else:
            # Convert emojis into meaningful words
            processed_text = convert_emojis(text)

            # Use the trained ML model
            prediction = model.predict([processed_text])[0]

        return jsonify({
            "text": text,
            "sentiment": str(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Run server
if __name__ == "__main__":
    app.run(debug=True, port=5000)
