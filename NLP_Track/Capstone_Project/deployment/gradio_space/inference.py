
# Create the inference engine

import os
import json
import joblib

import numpy as np
import torch

from pathlib import Path

from huggingface_hub import snapshot_download

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


DEVICE = torch.device("cpu")


# Load model repository information
with open(
    Path(__file__).parent / "space_config.json"
) as f:

    space_config = json.load(f)


MODEL_ID = space_config["model_id"]


# Download the model
MODEL_PATH = Path(

    snapshot_download(
        repo_id=MODEL_ID,
        repo_type="model"
    )

)


with open(
    MODEL_PATH / "deployment_config.json"
) as f:

    config = json.load(f)


MODEL_TYPE = config["model_type"]

THRESHOLD = config["confidence_threshold"]

CATEGORIES = config["categories"]

ID2LABEL = {
    int(k): v
    for k, v in config["id2label"].items()
}


# ========================================
# Load DistilBERT
# ========================================

if MODEL_TYPE == "DistilBERT":

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model = model.to(DEVICE)

    model.eval()


# ========================================
# Load Classical Model
# ========================================

elif MODEL_TYPE == "TF-IDF + Logistic Regression":

    from preprocessing import clean_text

    model = joblib.load(

        MODEL_PATH /
        "tfidf_logistic_regression.joblib"

    )


# ========================================
# Load Bi-LSTM
# ========================================

elif MODEL_TYPE == "Bi-LSTM":

    from preprocessing import clean_text

    from bilstm import BiLSTMClassifier

    with open(
        MODEL_PATH / "config.json"
    ) as f:

        bilstm_config = json.load(f)

    with open(
        MODEL_PATH / "vocab.json"
    ) as f:

        vocab = json.load(f)

    model = BiLSTMClassifier(

        vocab_size=bilstm_config["vocab_size"],

        embedding_dim=bilstm_config["embedding_dim"],

        hidden_dim=bilstm_config["hidden_dim"],

        num_layers=bilstm_config["num_layers"],

        num_classes=bilstm_config["num_classes"],

        dropout=bilstm_config["dropout"],

        pad_idx=bilstm_config["pad_idx"]

    )

    model.load_state_dict(

        torch.load(

            MODEL_PATH / "best_bilstm.pt",

            map_location=DEVICE,

            weights_only=True

        )

    )

    model.to(DEVICE)

    model.eval()

else:

    raise ValueError(
        f"Unsupported model: {MODEL_TYPE}"
    )


# ========================================
# Prediction function
# ========================================

def predict_probabilities(text):

    if MODEL_TYPE == "DistilBERT":

        inputs = tokenizer(

            text,

            return_tensors="pt",

            truncation=True,

            max_length=config[
                "transformer_max_length"
            ]

        )

        with torch.inference_mode():

            logits = model(**inputs).logits

            probabilities = torch.softmax(
                logits,
                dim=-1
            )[0].numpy()

        class_ids = np.arange(
            len(probabilities)
        )


    elif MODEL_TYPE == "TF-IDF + Logistic Regression":

        cleaned = clean_text(text)

        probabilities = model.predict_proba(
            [cleaned]
        )[0]

        class_ids = model.classes_


    elif MODEL_TYPE == "Bi-LSTM":

        cleaned = clean_text(text)

        max_len = bilstm_config["max_len"]

        unk_idx = bilstm_config["unk_idx"]

        pad_idx = bilstm_config["pad_idx"]

        tokens = cleaned.split()[:max_len]

        ids = [
            vocab.get(token, unk_idx)
            for token in tokens
        ]

        if not ids:
            ids = [unk_idx]

        length = len(ids)

        ids += [pad_idx] * (
            max_len - length
        )

        input_ids = torch.tensor(
            [ids],
            dtype=torch.long
        )

        lengths = torch.tensor(
            [length],
            dtype=torch.long
        )

        with torch.inference_mode():

            logits = model(
                input_ids,
                lengths
            )

            probabilities = torch.softmax(
                logits,
                dim=-1
            )[0].numpy()

        class_ids = np.arange(
            len(probabilities)
        )

    return probabilities, class_ids


# ========================================
# Top-K predictions with abstention
# ========================================

def classify_abstract(text):

    if not isinstance(text, str) or not text.strip():

        return (
            "Please enter a valid abstract.",
            {}
        )

    probabilities, class_ids = predict_probabilities(
        text.strip()
    )

    top_indices = np.argsort(
        probabilities
    )[::-1][:3]

    predictions = {}

    for index in top_indices:

        category = ID2LABEL[
            int(class_ids[index])
        ]

        name = CATEGORIES[category]

        predictions[
            f"{category} — {name}"
        ] = float(probabilities[index])

    best_index = top_indices[0]

    confidence = float(
        probabilities[best_index]
    )

    category = ID2LABEL[
        int(class_ids[best_index])
    ]

    research_area = CATEGORIES[category]

    if confidence >= THRESHOLD:

        decision = (
            f"### Accepted Prediction\n\n"
            f"**Category:** {category}\n\n"
            f"**Research Area:** {research_area}\n\n"
            f"**Confidence:** {confidence:.2%}\n\n"
            f"**Threshold:** {THRESHOLD:.2%}"
        )

    else:

        decision = (
            f"### Abstained Prediction\n\n"
            f"**I don't know — Human review required.**\n\n"
            f"**Tentative category:** {category}\n\n"
            f"**Confidence:** {confidence:.2%}\n\n"
            f"**Threshold:** {THRESHOLD:.2%}"
        )

    return decision, predictions
