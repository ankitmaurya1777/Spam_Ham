import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load data - file has label and text both in first column, separated by tab
rows = []
with open("spamhamdata.csv", "r", encoding="latin-1", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        # Remove outer quotes if present
        if line.startswith('"') and '"' in line[1:]:
            line = line[1:line.rfind('"')]
        
        # Split by first tab to separate label from text
        if "\t" in line:
            parts = line.split("\t", 1)
            label = parts[0].strip().lower()
            text = parts[1].strip() if len(parts) > 1 else ""
            
            # Extract label (ham or spam)
            if "ham" in label:
                label = "ham"
            elif "spam" in label:
                label = "spam"
            else:
                continue
            
            if text:
                rows.append({"label": label, "text": text})

df = pd.DataFrame(rows)
print(f"✓ Loaded {len(df)} messages")
print(f"✓ Label distribution: {df['label'].value_counts().to_dict()}\n")

# Text cleaning function
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # Remove URLs
    text = re.sub(r"[^a-z0-9\s]", "", text)     # Keep only alphanumeric and spaces
    text = re.sub(r"\s+", " ", text).strip()    # Remove extra spaces
    return text

# Apply text cleaning
df["text_clean"] = df["text"].apply(clean_text)
df = df[df["text_clean"].str.len() > 3]  # Keep only messages with >3 chars after cleaning

print(f"✓ After cleaning: {len(df)} messages")
print(f"✓ Final label distribution: {df['label'].value_counts().to_dict()}\n")

# Binary encoding: 0=ham, 1=spam
df["label_encoded"] = (df["label"] == "spam").astype(int)

X = df["text_clean"].values
y = df["label_encoded"].values

# Train-test split (NO stratify - let it handle the split naturally)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print(f"✓ Train set: {len(X_train)}, Test set: {len(X_test)}\n")

# Pipeline: TF-IDF + Logistic Regression
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        stop_words="english",
        max_features=3000
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

print("Training model...")
pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n Accuracy: {accuracy:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(pipe, "spam_ham_kaggle_model.joblib")
print("\n Model saved to spam_ham_kaggle_model.joblib\n")

# Interactive inference
print("="*60)
print("SPAM/HAM CLASSIFIER - Enter messages to classify")
print("="*60)

while True:
    user_input = input("\nEnter message (or type 'quit' to exit): ").strip()
    if user_input.lower() == "quit":
        break
    if not user_input:
        continue
    
    # Clean and predict
    cleaned_msg = clean_text(user_input)
    pred_label = pipe.predict([cleaned_msg])[0]
    confidence = pipe.predict_proba([cleaned_msg])[0]
    
    label_name = "SPAM " if pred_label == 1 else "HAM "
    conf_pct = (max(confidence) * 100)
    
    print(f"→ {label_name} (Confidence: {conf_pct:.2f}%)")










