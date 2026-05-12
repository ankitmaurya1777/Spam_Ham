from flask import Flask, render_template, request
import joblib
import re
import pandas as pd

app = Flask(__name__)

# ✅ Load trained model
model = joblib.load("spam_ham_kaggle_model.joblib")

# ✅ Same cleaning function as training
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html",
        prediction=None,
        confidence=None,
        message_text=""
    )


@app.route("/predict", methods=["POST"])
def predict():
    raw_message = request.form.get("message", "")

    if not raw_message.strip():
        return render_template(
            "index.html",
            prediction="Please enter a message.",
            confidence=None,
            message_text=raw_message
        )

    cleaned_msg = clean_text(raw_message)

    # ✅ Prediction
    pred = model.predict([cleaned_msg])[0]
    proba = model.predict_proba([cleaned_msg])[0]
    confidence = round(float(max(proba)) * 100, 2)

    # ✅ 0 = ham, 1 = spam
    label = "SPAM" if pred == 1 else "HAM (Not Spam)"

    return render_template(
        "index.html",
        prediction=label,
        confidence=confidence,
        message_text=raw_message
    )


if __name__ == "__main__":
    app.run(debug=True)
