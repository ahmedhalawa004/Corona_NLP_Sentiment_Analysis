# COVID-19 Twitter Sentiment Analysis

An end-to-end Natural Language Processing (NLP) and deep learning project that classifies COVID-19-related tweets into **Positive**, **Neutral**, or **Negative** sentiment. It compares three deep learning models — **Simple RNN**, **BiLSTM**, and **DistilBERT** — and provides an interactive Streamlit application for live predictions.

<p align="center">
  <a href="https://coronanlpsentimentanalysis.streamlit.app/"><strong>🚀 Try the Live Streamlit App</strong></a>
</p>

---

## Project Overview

The objective of this project is to analyze the sentiment expressed in short social-media messages. The workflow covers dataset preparation, text preprocessing, exploratory data analysis, deep learning model development, evaluation, model saving, and deployment.

Users can enter a tweet or text in the web application, select one of the trained models, and view the predicted sentiment together with its confidence and class probabilities.

## Live Demo

**[Open the COVID-19 Twitter Sentiment Analysis App](https://coronanlpsentimentanalysis.streamlit.app/)**

The application supports three sentiment classes:

- **Positive**
- **Neutral**
- **Negative**

## Dataset

The project uses the Corona NLP Twitter sentiment dataset provided in the repository:

- `Dataset/Corona_NLP_train.csv`
- `Dataset/Corona_NLP_test.csv`

The original dataset contains five sentiment labels. They are consolidated into three classes for this project:

| Original labels | Final label |
|---|---|
| Extremely Negative, Negative | Negative |
| Neutral | Neutral |
| Positive, Extremely Positive | Positive |
| Irrelevant | Removed |

After cleaning the training dataset and removing missing, duplicate, and irrelevant records, the resulting data contains **41,157 tweets**.

| Sentiment | Number of tweets |
|---|---:|
| Positive | 18,046 |
| Negative | 15,398 |
| Neutral | 7,713 |
| **Total** | **41,157** |

> **Evaluation note:** Model comparison metrics are calculated using stratified 80/20 train/test splits created from the cleaned training dataset. The supplied `Corona_NLP_test.csv` is also loaded and cleaned in the notebook, but it is not the source of the comparison metrics shown below.

## Project Workflow

1. **Data loading and cleaning** — load the CSV files, handle missing values and duplicates, and remove irrelevant records.
2. **Sentiment label consolidation** — combine the original five labels into Positive, Neutral, and Negative.
3. **Exploratory Data Analysis (EDA)** — examine sentiment distribution and tweet-length patterns.
4. **Text preprocessing** — lowercase text, expand contractions, remove URLs, HTML tags and user mentions, process hashtags and emojis, remove non-alphabetic characters, tokenize, remove stop words while preserving negations, and apply lemmatization.
5. **Label encoding** — convert sentiment labels into numerical values.
6. **Tokenization and padding** — prepare padded sequences for the Keras models and use the DistilBERT tokenizer for transformer inputs.
7. **Model training and evaluation** — train Simple RNN, BiLSTM, and DistilBERT and compare their performance.
8. **Model saving and deployment** — save trained models and preprocessing artifacts, then load them into the Streamlit application.

## Models

### 1. Simple RNN

A recurrent neural network that processes text sequences using an embedding layer and a SimpleRNN layer, followed by dropout and dense classification layers.

### 2. BiLSTM

A Bidirectional Long Short-Term Memory network that processes the sequence in both directions to capture contextual information from preceding and following words.

### 3. DistilBERT

A pretrained `distilbert-base-uncased` transformer fine-tuned for three-class sentiment classification. It uses its own tokenizer and contextual representations to understand the relationships between words.

## Model Performance

The following results were obtained on the notebook's held-out evaluation data. Precision, recall, and F1-score use weighted averaging.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Simple RNN | 78.57% | 78.30% | 78.57% | 78.24% |
| BiLSTM | 83.08% | 83.06% | 83.08% | 82.96% |
| **DistilBERT** | **91.40%** | **91.41%** | **91.40%** | **91.37%** |

**Best-performing model: DistilBERT**

DistilBERT achieved the highest scores among the evaluated models. Its pretrained contextual representations and bidirectional self-attention help it capture relationships between words more effectively than the recurrent models in this experiment.

## Streamlit Application

The web application provides an interactive interface where users can:

- Enter or paste a tweet or English text.
- Choose between **BiLSTM**, **DistilBERT**, and **Simple RNN**.
- Generate a sentiment prediction.
- View the predicted sentiment.
- View the prediction confidence.
- Inspect the probability assigned to each sentiment class.

**[Launch the Live App](https://coronanlpsentimentanalysis.streamlit.app/)**

## Repository Structure

```text
Corona_NLP_Sentiment_Analysis/
│
├── .devcontainer/
│   └── devcontainer.json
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
├── Corona_NLP_Sentiment_Analysis.ipynb
├── app.py
├── requirements.txt
├── .gitattributes
└── README.md
```

## Run the Project Locally

### Prerequisites

- Python 3.12
- Git
- Git LFS
- pip

### 1. Clone the repository

The DistilBERT model weights are stored using Git LFS. Install and initialize Git LFS before cloning:

```bash
git lfs install
git clone https://github.com/ahmedhalawa215-stack/Corona_NLP_Sentiment_Analysis.git
cd Corona_NLP_Sentiment_Analysis
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Keep the `saved_models/` directory and its contents in their expected locations so that the application can load the trained models and preprocessing artifacts.

## Technologies Used

- **Python** — core programming language
- **Pandas and NumPy** — data handling and numerical operations
- **NLTK** — tokenization, stop-word removal, and lemmatization
- **emoji and contractions** — text normalization
- **TensorFlow / Keras** — Simple RNN and BiLSTM models
- **Hugging Face Transformers** — DistilBERT
- **PyTorch** — transformer inference and training
- **Scikit-learn** — label encoding and evaluation metrics
- **Matplotlib and Seaborn** — data visualization
- **Streamlit** — interactive web application

## Limitations

- The models are trained on English-language tweets.
- Sarcasm, irony, slang, and context-dependent expressions may be difficult to classify correctly.
- A high confidence score does not guarantee that a prediction is correct.
- The training data focuses on COVID-19-related Twitter content, so results may differ when the models are used on unrelated text domains.

## Author

**Ahmed Halawa**

- GitHub: [ahmedhalawa215-stack](https://github.com/ahmedhalawa215-stack)

---

This project was developed for educational purposes to demonstrate practical skills in Natural Language Processing, deep learning, model evaluation, and Streamlit deployment.
