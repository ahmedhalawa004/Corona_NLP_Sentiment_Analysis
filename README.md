# COVID-19 Twitter Sentiment Analysis

An end-to-end Natural Language Processing (NLP) and deep learning project that classifies COVID-19-related tweets into **Positive**, **Neutral**, or **Negative** sentiment. The project compares three neural-network approaches — Simple RNN, BiLSTM, and DistilBERT — and deploys them in an interactive Streamlit web application.

<p align="center">
  <a href="https://coronanlpsentimentanalysis.streamlit.app/"><strong>🚀 Try the Live Streamlit App</strong></a>
</p>

## Project Overview

The goal is to build and evaluate sentiment-classification models for short social-media text, then make the trained models available through a simple web interface.

The original dataset contains five sentiment labels. For this project, they are consolidated into three classes:

| Original label | Project label |
|---|---|
| Extremely Negative, Negative | Negative |
| Neutral | Neutral |
| Positive, Extremely Positive | Positive |
| Irrelevant | Removed |

## Dataset

The project uses the **Corona NLP** Twitter sentiment dataset, with the following files:

- `Dataset/Corona_NLP_train.csv`
- `Dataset/Corona_NLP_test.csv`

The notebook loads both files, removes missing and duplicate records, and removes the `Irrelevant` class. It then maps the remaining sentiment labels to Positive, Neutral, and Negative.

The cleaned training data contains **41,157 tweets**:

| Sentiment | Number of tweets |
|---|---:|
| Positive | 18,046 |
| Negative | 15,398 |
| Neutral | 7,713 |
| **Total** | **41,157** |

## Workflow

1. **Data loading and cleaning** — load the CSV files, remove missing values and duplicates, and exclude irrelevant records.
2. **Label consolidation** — convert the original five sentiment labels into three classes.
3. **Exploratory Data Analysis** — inspect class distribution and tweet-length patterns.
4. **Text preprocessing** — lowercase text, expand contractions, remove URLs, HTML tags and user mentions, handle hashtags and emojis, remove non-alphabetic characters, tokenize, remove stop words while preserving negation words, and apply lemmatization.
5. **Label encoding** — encode the three sentiment classes for model training.
6. **Tokenization and padding** — prepare padded sequences for the Keras models and transformer tokenization for DistilBERT.
7. **Model training and evaluation** — train Simple RNN, BiLSTM, and DistilBERT, then compare their classification metrics.
8. **Model saving and deployment** — save the trained models and preprocessing artifacts, and load them in the Streamlit application.

> **Note on evaluation:** The notebook creates stratified 80/20 train/test splits from the cleaned training CSV for the model comparisons. The supplied `Corona_NLP_test.csv` is loaded and cleaned in the notebook, but the reported comparison metrics are calculated from the internal holdout splits.

## Models

### 1. Simple RNN
A recurrent neural network with an embedding layer, a SimpleRNN layer, dropout, and dense classification layers.

### 2. BiLSTM
A bidirectional LSTM model designed to learn sequence information from both directions. It uses an embedding layer, bidirectional LSTM, dropout, and dense layers.

### 3. DistilBERT
A pretrained `distilbert-base-uncased` transformer fine-tuned for three-class sentiment classification. The model uses the original tweet text and transformer tokenization with a maximum sequence length of 128.

## Model Performance

The following results are from the notebook's held-out evaluation data. Precision, recall, and F1-score use weighted averaging.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Simple RNN | 78.57% | 78.30% | 78.57% | 78.24% |
| BiLSTM | 83.08% | 83.06% | 83.08% | 82.96% |
| **DistilBERT** | **91.40%** | **91.41%** | **91.40%** | **91.37%** |

**Best-performing model: DistilBERT**

DistilBERT achieved the strongest results among the three tested models. It benefits from pretrained contextual representations, which help it capture relationships between words in a tweet.

## Streamlit Application

The deployed application allows users to:

- Enter or paste a tweet or any English text.
- Select a model: **BiLSTM**, **DistilBERT**, or **Simple RNN**.
- Run a sentiment prediction.
- View the predicted sentiment.
- View the prediction confidence and probability for each sentiment class.

**Live application:** https://coronanlpsentimentanalysis.streamlit.app/

## Repository Structure

```text
Corona_NLP_Sentiment_Analysis/
│
├── Dataset/
│   ├── Corona_NLP_train.csv
│   └── Corona_NLP_test.csv
│
├── saved_models/
│   ├── distilbert_sentiment_model/
│   ├── lstm_model.keras
│   ├── rnn_model.keras
│   ├── keras_tokenizer.pkl
│   ├── label_encoder.pkl
│   └── sequence_config.json
│
├── .devcontainer/
│   └── devcontainer.json
│
├── Corona_NLP_Sentiment_Analysis.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Run the Project Locally

### Requirements

- Python 3.12 is recommended for the deployment environment.
- Git
- Git LFS (required to download the DistilBERT model weights)
- pip

### 1. Install Git LFS and clone the repository

Install [Git LFS](https://git-lfs.com/) and initialize it:

```bash
git lfs install
```

Then clone the repository:

```bash
git clone https://github.com/ahmedhalawa215-stack/Corona_NLP_Sentiment_Analysis.git
cd Corona_NLP_Sentiment_Analysis
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

The application will be available at the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

The trained model files in `saved_models/` must remain in their expected locations for the application to load them. The DistilBERT `model.safetensors` weights are stored with Git LFS, so Git LFS must be installed when cloning the repository.

## Technologies

- **Python** — core programming language
- **Pandas and NumPy** — data handling
- **NLTK** — tokenization, stop-word removal, and lemmatization
- **emoji and contractions** — text normalization
- **TensorFlow / Keras** — Simple RNN and BiLSTM
- **Hugging Face Transformers** — DistilBERT
- **PyTorch** — transformer model inference and training
- **Scikit-learn** — label encoding and evaluation metrics
- **Matplotlib and Seaborn** — exploratory visualizations
- **Streamlit** — interactive web application

## Limitations

- The models are trained for English-language text.
- Sarcasm, irony, slang, and context-dependent expressions can be difficult to classify correctly.
- A high confidence score does not guarantee that a prediction is correct.
- The model is focused on sentiment in COVID-19-related Twitter data, so performance may differ on unrelated text domains.

## Author

**Ahmed Halawa**

- GitHub: [ahmedhalawa215-stack](https://github.com/ahmedhalawa215-stack)

---

This project was developed for educational purposes as a practical application of NLP, deep learning, model evaluation, and Streamlit deployment.
