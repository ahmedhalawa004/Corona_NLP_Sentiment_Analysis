
import json
import re
import joblib
import emoji
import contractions
import nltk
import numpy as np
import streamlit as st
import tensorflow as tf
import torch

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Sentiment Analysis")

st.write(
    "Predict the sentiment of a tweet using a trained deep learning model."
)

st.info("Best Performing Model: DistilBERT")


# ---------------- MODEL PATHS ----------------

MODEL_DIR = Path("saved_models")

LABEL_PATH = MODEL_DIR / "label_encoder.pkl"
TOKENIZER_PATH = MODEL_DIR / "keras_tokenizer.pkl"
CONFIG_PATH = MODEL_DIR / "sequence_config.json"

LSTM_PATH = MODEL_DIR / "lstm_model.keras"
RNN_PATH = MODEL_DIR / "rnn_model.keras"

BERT_PATH = MODEL_DIR / "distilbert_sentiment_model"


# ---------------- TEXT PREPROCESSING ----------------

@st.cache_resource
def load_text_tools():

    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    stop_words = set(stopwords.words("english"))

    stop_words.difference_update({
        "not",
        "no",
        "nor",
        "never"
    })

    return (
        stop_words,
        WordNetLemmatizer(),
        TreebankWordTokenizer()
    )


def clean_text(text):

    stop_words, lemmatizer, tokenizer = load_text_tools()

    text = str(text).lower()

    text = contractions.fix(text)

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"<.*?>", "", text)

    text = re.sub(r"@\w+", "", text)

    text = text.replace("#", "")

    text = emoji.demojize(text, delimiters=(" ", " "))

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    words = tokenizer.tokenize(text)

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# ---------------- LOAD COMMON FILES ----------------

@st.cache_resource
def load_common_files():

    label_encoder = joblib.load(LABEL_PATH)

    keras_tokenizer = joblib.load(TOKENIZER_PATH)

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        sequence_config = json.load(file)

    return label_encoder, keras_tokenizer, sequence_config


# ---------------- LOAD KERAS MODELS ----------------

@st.cache_resource
def load_keras_model(model_path):

    return tf.keras.models.load_model(model_path)


# ---------------- LOAD DISTILBERT ----------------

@st.cache_resource
def load_bert_model():

    tokenizer = AutoTokenizer.from_pretrained(BERT_PATH)

    model = AutoModelForSequenceClassification.from_pretrained(BERT_PATH)

    model.eval()

    return tokenizer, model


# ---------------- MODEL SELECTION ----------------

model_choice = st.selectbox(
    "Choose a model",
    ["BiLSTM", "DistilBERT", "Simple RNN"]
)


# ---------------- USER INPUT ----------------

user_text = st.text_area(
    "Enter a tweet or text",
    height=160,
    placeholder="Type your text here..."
)


# ---------------- PREDICTION ----------------

if st.button("Predict Sentiment", type="primary", use_container_width=True):

    if not user_text.strip():

        st.warning("Please enter some text.")

    else:

        try:

            label_encoder, keras_tokenizer, sequence_config = load_common_files()

            labels = label_encoder.classes_

            if model_choice in ["BiLSTM", "Simple RNN"]:

                model_path = (
                    LSTM_PATH
                    if model_choice == "BiLSTM"
                    else RNN_PATH
                )

                if not model_path.exists():

                    st.error(f"Model file not found: {model_path}")

                    st.stop()

                model = load_keras_model(str(model_path))

                processed_text = clean_text(user_text)

                sequence = keras_tokenizer.texts_to_sequences(
                    [processed_text]
                )

                padded = pad_sequences(
                    sequence,
                    maxlen=sequence_config["max_len"],
                    padding="post",
                    truncating="post"
                )

                probabilities = model.predict(
                    padded,
                    verbose=0
                )[0]

            else:

                if not BERT_PATH.exists():

                    st.error(f"Model folder not found: {BERT_PATH}")

                    st.stop()

                tokenizer, model = load_bert_model()

                inputs = tokenizer(
                    user_text,
                    return_tensors="pt",
                    truncation=True,
                    padding="max_length",
                    max_length=128
                )

                with torch.no_grad():

                    logits = model(**inputs).logits

                    probabilities = torch.softmax(
                        logits,
                        dim=1
                    ).cpu().numpy()[0]

            predicted_index = int(np.argmax(probabilities))

            predicted_label = labels[predicted_index]

            confidence = float(probabilities[predicted_index])

            st.subheader(f"Predicted Sentiment: {predicted_label}")

            st.metric(
                "Confidence",
                f"{confidence:.2%}"
            )

            st.write("Class probabilities")

            for label, probability in zip(labels, probabilities):

                st.write(f"**{label}:** {probability:.2%}")

                st.progress(float(probability))

        except Exception as error:

            st.error(f"Prediction failed: {error}")
