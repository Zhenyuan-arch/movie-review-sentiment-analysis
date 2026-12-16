
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import json
import re
import html

from pathlib import Path
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# Text preprocessing
# ==========================================

def clean_text(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def encode_text(text, vocab, max_len):
    tokens = tokenize(text)[:max_len]
    ids = [vocab.get(token, 1) for token in tokens]
    ids += [0] * (max_len - len(ids))
    return ids


# ==========================================
# Original LSTM architecture
# ==========================================

class SentimentLSTM(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, 128, padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, 2)

    def forward(self, x):

        lengths = (x != 0).sum(dim=1).clamp(min=1)

        embedded = self.embedding(x)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        combined = torch.cat(
            (hidden[-2], hidden[-1]), dim=1
        )

        return self.fc(self.dropout(combined))


# ==========================================
# Load trained models
# ==========================================

@st.cache_resource
def load_models():

    lr = joblib.load(
        BASE / "models/logistic_regression.joblib"
    )

    tfidf = joblib.load(
        BASE / "models/tfidf_vectorizer.joblib"
    )

    with open(BASE / "models/lstm_vocab.json") as f:
        vocab = json.load(f)

    with open(BASE / "models/lstm_config.json") as f:
        config = json.load(f)

    lstm = SentimentLSTM(
        config["vocab_size"]
    ).to(device)

    lstm.load_state_dict(
        torch.load(
            BASE / "models/lstm_best.pt",
            map_location=device,
            weights_only=True
        )
    )

    lstm.eval()

    bert_path = BASE / "models/distilbert_best"
    repo_id = "xiaoweijun/imdb-distilbert-sentiment"

    if (bert_path / "model.safetensors").is_file():
        model_source = str(bert_path)
        local_only = True
    else:
        model_source = repo_id
        local_only = False

    bert_tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        local_files_only=local_only,
        token=False
    )

    bert = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        local_files_only=local_only,
        token=False
    ).to(device)

    bert.eval()

    return (
        lr, tfidf, lstm, vocab,
        config, bert_tokenizer, bert
    )


# ==========================================
# Prediction functions
# ==========================================

def predict_sentiment(review, resources):

    lr, tfidf, lstm, vocab, config, tokenizer, bert = resources

    text = clean_text(review)

    if not text:
        raise ValueError("Please enter a valid review.")

    # Logistic Regression
    features = tfidf.transform([text])
    lr_probs = lr.predict_proba(features)[0]

    lr_probs = np.array([
        lr_probs[list(lr.classes_).index(0)],
        lr_probs[list(lr.classes_).index(1)]
    ])

    # LSTM
    ids = encode_text(
        text, vocab, config["max_len"]
    )

    tensor = torch.tensor(
        [ids], dtype=torch.long
    ).to(device)

    with torch.inference_mode():

        lstm_probs = torch.softmax(
            lstm(tensor), dim=1
        )[0].cpu().numpy()

    # DistilBERT
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
        if key in ["input_ids", "attention_mask"]
    }

    with torch.inference_mode():

        bert_probs = torch.softmax(
            bert(**inputs).logits,
            dim=1
        )[0].cpu().numpy()

    return {
        "Logistic Regression": lr_probs,
        "Bidirectional LSTM": lstm_probs,
        "DistilBERT": bert_probs
    }


# ==========================================
# Streamlit interface
# ==========================================

def main():

    st.title("🎬 Movie Review Sentiment Analysis")

    st.caption(
        "A comparative study of traditional machine "
        "learning and deep learning models."
    )

    with st.sidebar:

        st.header("About the Project")

        st.write(
            "This project compares three sentiment "
            "classification models using the IMDb dataset."
        )

        st.metric("Training Reviews", "20,000")
        st.metric("Validation Reviews", "5,000")
        st.metric("Test Reviews", "25,000")
        st.metric("Models", "3")

        st.write(f"Running on: {device}")

        st.info(
            "All models were trained or fine-tuned "
            "as part of this project."
        )

    tab1, tab2, tab3 = st.tabs([
        "Sentiment Prediction",
        "Model Performance",
        "Error Analysis"
    ])

    # ======================================
    # Tab 1: Sentiment Prediction
    # ======================================

    with tab1:

        st.header("Analyze a Movie Review")

        st.write(
            "Enter an English movie review and compare "
            "the predictions of all three models."
        )

        review = st.text_area(
            "Movie Review",
            height=180,
            placeholder="Type your movie review here..."
        )

        if st.button(
            "Analyze Sentiment",
            type="primary"
        ):

            if not clean_text(review):

                st.warning("Please enter a movie review.")

            else:

                with st.spinner("Analyzing sentiment..."):

                    resources = load_models()

                    predictions = predict_sentiment(
                        review, resources
                    )

                st.subheader("Prediction Results")

                cols = st.columns(3)

                rows = []

                for col, (name, probs) in zip(
                    cols, predictions.items()
                ):

                    label = int(np.argmax(probs))

                    sentiment = (
                        "Positive" if label == 1
                        else "Negative"
                    )

                    confidence = float(probs[label])

                    with col:

                        st.subheader(name)

                        if label == 1:
                            st.success("😊 Positive")
                        else:
                            st.error("😞 Negative")

                        st.metric(
                            "Predicted Probability",
                            f"{confidence:.2%}"
                        )

                        st.progress(confidence)

                    rows.append({
                        "Model": name,
                        "Negative": float(probs[0]),
                        "Positive": float(probs[1])
                    })

                probability_df = pd.DataFrame(rows)

                st.subheader("Probability Comparison")

                st.bar_chart(
                    probability_df.set_index("Model")
                )

                st.caption(
                    "Predicted probabilities are not "
                    "necessarily calibrated confidence scores."
                )

    # ======================================
    # Tab 2: Model Performance
    # ======================================

    with tab2:

        st.header("Official Test Set Performance")

        results = pd.read_csv(
            BASE / "results/final_test_results.csv"
        )

        best = results.loc[
            results["Accuracy"].idxmax()
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric("Best Model", best["Model"])

        c2.metric(
            "Best Accuracy",
            f"{best['Accuracy']:.2%}"
        )

        c3.metric(
            "Best F1-score",
            f"{best['F1-score']:.2%}"
        )

        st.dataframe(
            results.round(4),
            hide_index=True,
            width="stretch"
        )

        st.bar_chart(
            results.set_index("Model")[
                ["Accuracy", "Precision", "Recall", "F1-score"]
            ],
            stack=False
        )

        st.subheader("Training Time Comparison")

        st.bar_chart(
            results.set_index("Model")[
                ["Training Time (s)"]
            ]
        )

        st.subheader("Confusion Matrices")

        image_path = (
            BASE / "figures/final_test_confusion_matrices.png"
        )

        if image_path.exists():
            st.image(str(image_path))

    # ======================================
    # Tab 3: Error Analysis
    # ======================================

    with tab3:

        st.header("Error Analysis")

        st.subheader("Performance by Review Length")

        length_results = pd.read_csv(
            BASE / "results/review_length_analysis.csv"
        )

        st.dataframe(
            length_results.round(4),
            hide_index=True
        )

        image_path = (
            BASE / "figures/review_length_analysis.png"
        )

        if image_path.exists():
            st.image(str(image_path))

        st.write(
            "Logistic Regression performs more consistently "
            "across different review lengths. LSTM and "
            "DistilBERT may lose information when long "
            "reviews are truncated."
        )

        st.divider()

        st.subheader("Performance on Reviews with Negation")

        negation_results = pd.read_csv(
            BASE / "results/negation_analysis.csv"
        )

        st.dataframe(
            negation_results.round(4),
            hide_index=True
        )

        image_path = (
            BASE / "figures/negation_analysis.png"
        )

        if image_path.exists():
            st.image(str(image_path))

        st.write(
            "DistilBERT achieves the highest accuracy "
            "in both negation groups."
        )

        st.caption(
            "Negation groups are identified using keyword "
            "matching rather than full semantic analysis."
        )

        st.divider()

        st.subheader("Shared Classification Errors")

        summary_path = (
            BASE / "results/shared_error_summary.csv"
        )

        if summary_path.exists():

            summary = pd.read_csv(summary_path)

            counts = summary.set_index(
                "Metric"
            )["Count"].to_dict()

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "All Models Correct",
                f"{counts['All Models Correct']:,}"
            )

            c2.metric(
                "All Models Incorrect",
                f"{counts['All Models Incorrect']:,}"
            )

            c3.metric(
                "Only DistilBERT Correct",
                f"{counts['Only DistilBERT Correct']:,}"
            )

        else:
            st.warning(
                "Shared error summary is unavailable."
            )

        st.info(
            "This analysis highlights the strengths and "
            "limitations of different NLP approaches."
        )

    st.divider()

    st.caption(
        "IMDb Sentiment Analysis Project | "
        "Logistic Regression · Bi-LSTM · DistilBERT"
    )


if __name__ == "__main__":
    main()
