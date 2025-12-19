import joblib
import re
import streamlit as st
import nltk
from nltk.corpus import stopwords

# --- load artifacts ---
MODEL_PATH = "svm_model.joblib"
VECT_PATH  = "tfidf_vectorizer.joblib"
svm_model  = joblib.load(MODEL_PATH)
tfidf      = joblib.load(VECT_PATH)

# --- same cleaner used in training (must match!) ---
nltk.download('stopwords', quiet=True)
STOPWORDS = set(stopwords.words('english'))
NEGATION_WORDS = {"not", "no", "nor", "don't", "didn't", "doesn't", "won't", "can't", "isn't", "wasn't", "weren't", "haven't", "hasn't", "hadn't"}

def basic_clean(s: str) -> str:
    if not isinstance(s, str): 
        return ""
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    tokens = []
    for t in s.split():
        if t not in STOPWORDS or t in NEGATION_WORDS:
            tokens.append(t)
    return " ".join(tokens)

# --- UI ---
st.set_page_config(page_title="Sentiment Classifier", page_icon="💬", layout="centered")
st.title("💬 Sentiment Classifier")
st.write("Paste a review below and get an instant **Positive/Negative** prediction.")

text = st.text_area("Your review text", height=160, placeholder="Type or paste a review here...")

col1, col2 = st.columns(2)
with col1:
    run = st.button("Predict")
with col2:
    st.caption("Model: Linear SVM · Features: TF-IDF (5k)")

if run:
    if not text.strip():  # Check if input is empty
        st.warning("⚠️ Please enter a review before clicking Predict.")
    else:
        clean = basic_clean(text)
        X     = tfidf.transform([clean])
        pred  = svm_model.predict(X)[0]
        proba = svm_model.predict_proba(X)[0]
        classes = list(svm_model.classes_)
        p_pos = proba[classes.index("Positive")] if "Positive" in classes else None

        if pred == "Positive":
            st.success(f"Prediction: **Positive** 🎉 ")
        else:
            st.error(f"Prediction: **Negative** 😕 ")
