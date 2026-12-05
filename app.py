import json
import os
import pickle
import re
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import nltk
import contractions
import emoji

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "very", "too"}
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = contractions.fix(text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s_]", " ", text)
    tokens = text.split()
    cleaned = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 1]
    return " ".join(cleaned)


def resolve_models_dir():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        current_dir,
        os.path.join(current_dir, "saved_models"),
        os.path.dirname(current_dir),
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, "keras_tokenizer.pkl")) or os.path.exists(
            os.path.join(path, "bert_sentiment_model")
        ):
            return path
    return current_dir


MODELS_DIR = resolve_models_dir()


@st.cache_resource
def load_assets():
    label_encoder = None
    le_path = os.path.join(MODELS_DIR, "label_encoder.pkl")
    if os.path.exists(le_path):
        with open(le_path, "rb") as f:
            label_encoder = pickle.load(f)

    tokenizer = None
    tok_path = os.path.join(MODELS_DIR, "keras_tokenizer.pkl")
    if os.path.exists(tok_path):
        with open(tok_path, "rb") as f:
            tokenizer = pickle.load(f)

    max_len = 100
    cfg_path = os.path.join(MODELS_DIR, "sequence_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
            max_len = cfg.get("max_len", cfg.get("maxlen", max_len))

    seq_models = {}
    for name, fname in [("LSTM", "lstm_model.keras"), ("RNN", "rnn_model.keras")]:
        m_path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(m_path):
            seq_models[name] = tf.keras.models.load_model(m_path)

    bert_model = None
    bert_tokenizer = None
    bert_path = os.path.join(MODELS_DIR, "bert_sentiment_model")
    if os.path.exists(bert_path):
        bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
        bert_model = AutoModelForSequenceClassification.from_pretrained(bert_path)
        bert_model.eval()

    return label_encoder, tokenizer, max_len, seq_models, bert_model, bert_tokenizer


def get_class_names(label_encoder, num_classes):
    if label_encoder is not None and hasattr(label_encoder, "classes_"):
        return [str(c) for c in label_encoder.classes_]
    if num_classes == 3:
        return ["Negative", "Neutral", "Positive"]
    if num_classes == 2:
        return ["Negative", "Positive"]
    return [f"Class {i}" for i in range(num_classes)]


def predict_sequence(model, tokenizer, max_len, text):
    cleaned = preprocess_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
    probs = model.predict(padded, verbose=0)[0]
    probs = np.array(probs, dtype=float)
    if probs.sum() <= 0 or not np.isclose(probs.sum(), 1.0, atol=1e-2):
        exp_p = np.exp(probs - np.max(probs))
        probs = exp_p / exp_p.sum()
    return probs


def predict_bert(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu().numpy()
    return probs.astype(float)


st.set_page_config(page_title="Sentiment Analysis App", layout="centered")
st.title("Sentiment Analysis")
st.write("Enter a text, choose a model, and click Predict.")

label_encoder, tokenizer, max_len, seq_models, bert_model, bert_tokenizer = load_assets()

available_models = list(seq_models.keys())
if bert_model is not None and bert_tokenizer is not None:
    available_models.append("BERT / DistilBERT")

if not available_models:
    st.error("No trained models were found in the models directory.")
    st.stop()

selected_model = st.selectbox("Select Model", available_models)
user_text = st.text_area("Input Text", height=120, placeholder="Type your review or tweet here...")

if st.button("Predict"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        if selected_model in seq_models:
            if tokenizer is None:
                st.error("Tokenizer file (keras_tokenizer.pkl) is missing.")
                st.stop()
            probs = predict_sequence(seq_models[selected_model], tokenizer, max_len, user_text)
        else:
            probs = predict_bert(bert_model, bert_tokenizer, user_text)

        class_names = get_class_names(label_encoder, len(probs))
        if len(class_names) != len(probs):
            class_names = [f"Class {i}" for i in range(len(probs))]

        best_idx = int(np.argmax(probs))
        predicted_label = class_names[best_idx]
        confidence = float(probs[best_idx]) * 100.0

        st.subheader("Prediction Result")
        st.write(f"**Predicted Sentiment:** {predicted_label}")
        st.write(f"**Confidence:** {confidence:.2f}%")
        st.subheader("Class Probabilities")
        st.subheader("Class Probabilities")
        for cls, p in zip(class_names, probs):
            st.text(f"{cls}: {float(p) * 100:.2f}%")