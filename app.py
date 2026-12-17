import re
import time
import joblib
import streamlit as st
from transformers import pipeline

# 1. Page Configuration
st.set_page_config(
    page_title="Sentiment & Review Analysis Engine",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie & Product Review Sentiment Engine")
st.markdown(
    "Compare a **Traditional ML Baseline (TF-IDF + Logistic Regression)** against a "
    "**Deep Learning Transformer (DistilBERT)** in real time."
)

# 2. Preprocessing Function (Matches Step 2 Training Logic)
STOP_WORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
    'yours', 'he', 'him', 'his', 'she', 'her', 'hers', 'it', 'its', 'they',
    'them', 'their', 'theirs', 'what', 'which', 'who', 'whom', 'this', 'that',
    'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an',
    'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of',
    'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through',
    'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
    'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once'
}

def clean_text_for_tfidf(text: str) -> str:
    text = re.sub(r'<.*?>', ' ', str(text))
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [word for word in text.split() if word not in STOP_WORDS]
    return " ".join(words)

# 3. Load Models Once and Cache in Memory
@st.cache_resource
@st.cache_resource
def load_models():
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    lr_model = joblib.load("baseline_model.pkl")
    transformer = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    return tfidf, lr_model, transformer


with st.spinner("Loading ML and Transformer models..."):
    tfidf, lr_model, transformer = load_models()

# 4. Sample Quick-Test Buttons & Input Box
sample_reviews = {
    "Select a sample review (or type your own below)...": "",
    "Positive Review": "An absolute masterpiece! The cinematography was breathtaking and the performances kept me hooked until the final frame.",
    "Negative Review": "Complete waste of two hours. The plot made zero sense and the dialogue felt painfully robotic.",
    "Tricky Negation / Sarcasm": "I expected this movie to be a total disaster based on the trailer, but it wasn't bad at all—actually quite enjoyable!"
}

selected_sample = st.selectbox("Try a sample review:", list(sample_reviews.keys()))
default_text = sample_reviews[selected_sample]

user_review = st.text_area(
    "Enter a movie or product review:",
    value=default_text,
    height=140,
    placeholder="Type or paste any review here..."
)

# 5. Run Side-by-Side Analysis
if st.button("Analyze Sentiment", type="primary"):
    if not user_review.strip():
        st.warning("Please enter a review first before clicking Analyze.")
    else:
        col1, col2 = st.columns(2)

        # --- Left Column: Baseline ML ---
        with col1:
            st.subheader("⚡ Baseline: TF-IDF + Logistic Regression")
            start_ml = time.perf_counter()
            cleaned = clean_text_for_tfidf(user_review)
            vec_text = tfidf.transform([cleaned])
            pred = lr_model.predict(vec_text)[0]
            prob = lr_model.predict_proba(vec_text).max()
            latency_ml = (time.perf_counter() - start_ml) * 1000

            ml_label = "Positive 😊" if pred == 1 else "Negative 😞"
            st.metric(
                label="Predicted Sentiment",
                value=ml_label,
                delta=f"{prob * 100:.1f}% Confidence"
            )
            st.caption(f"Inference Latency: **{latency_ml:.2f} ms**")
            with st.expander("View Preprocessed Tokens"):
                st.code(cleaned if cleaned else "(empty after stopword removal)")

        # --- Right Column: DistilBERT Transformer ---
        with col2:
            st.subheader("🧠 Deep Learning: DistilBERT Transformer")
            start_dl = time.perf_counter()
            raw_clean = re.sub(r'<.*?>', ' ', user_review)
            result = transformer(raw_clean, truncation=True, max_length=512)[0]
            latency_dl = (time.perf_counter() - start_dl) * 1000

            dl_label = "Positive 😊" if result['label'] == "POSITIVE" else "Negative 😞"
            st.metric(
                label="Predicted Sentiment",
                value=dl_label,
                delta=f"{result['score'] * 100:.1f}% Confidence"
            )
            st.caption(f"Inference Latency: **{latency_dl:.2f} ms**")
            with st.expander("Why does this differ from TF-IDF?"):
                st.write(
                    "DistilBERT reads full sentence context and word order using self-attention, "
                    "whereas TF-IDF scores individual words and 2-word phrases independently."
                )
