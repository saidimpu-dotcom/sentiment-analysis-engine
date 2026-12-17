# End-to-End Sentiment & Review Analysis Engine

A full-stack NLP web application that classifies movie and product reviews in real time, benchmarking a traditional ML baseline (**TF-IDF + Logistic Regression**) against a pre-trained **DistilBERT** transformer.

## Key Highlights
- **Dataset:** Trained and evaluated on 50,000 IMDb reviews (`stanfordnlp/imdb`).
- **Baseline Model:** TF-IDF (unigrams + bigrams) + Logistic Regression (~88.5% accuracy, <5 ms latency).
- **Transformer Model:** `distilbert-base-uncased-finetuned-sst-2-english` (~91% accuracy).
- **Frontend:** Interactive side-by-side comparison UI built with Streamlit.

## Tech Stack
- **Language:** Python
- **Machine Learning & NLP:** Scikit-Learn, Hugging Face Transformers, PyTorch
- **Web Interface:** Streamlit

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Launch the web app:
   ```bash
   streamlit run app.py
   ```
##live demo: https://saidimpu-dotcom-sentiment-analysis-engine-app-ett8t5.streamlit.app/
