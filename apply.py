"""
Module 7 Week A — Integration Task: Domain-Shift Analysis.

Load a fine-tuned classifier from Hugging Face Hub and apply it to a corpus
of tech / entertainment / digital-culture news articles. The model id is read
from the environment (MODEL_HUB_ID), so the same code runs against your real
model locally and a substitute public model in CI.
"""

import os

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv  # python-dotenv; provided in requirements.txt
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_classifier(model_hub_id: str):
    """
    Load model and tokenizer from Hugging Face Hub.

    Returns (model, tokenizer).
    """
    #AutoModelForSequenceClassification.from_pretrained(model_hub_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_hub_id)
    #AutoTokenizer.from_pretrained(model_hub_id)
    tokenizer = AutoTokenizer.from_pretrained(model_hub_id)
    #return both
    return model, tokenizer


def predict(text: str, model, tokenizer):
    """
    Predict label and probability for a single string.

    Read the label name from model.config.id2label — do not hard-code.

    Returns (predicted_label_name, predicted_probability).
    """
    # Tokenize text with truncation, max_length=128, return_tensors="pt"
    inputs = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")

    # --- السطر المضاف لحل مشكلة DistilBERT ---
    inputs.pop("token_type_ids", None)
    # ---------------------------------------

    # Forward pass under torch.no_grad()
    with torch.no_grad():
        outputs = model(**inputs)

    # Softmax the logits along the last dim to get probabilities
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)

    # Get argmax index and the probability at that index
    conf, idx = torch.max(probabilities, dim=-1)

    predicted_index = idx.item()
    predicted_probability = conf.item()

    # Convert the index to a label name using model.config.id2label
    predicted_label_name = model.config.id2label[predicted_index]

    return (predicted_label_name, float(predicted_probability))

def apply_to_corpus(csv_path: str, model_hub_id: str, output_path: str) -> None:
    """
    Read corpus CSV (columns: article_id, text, category_keyword, source),
    predict for every row using the `text` column as model input,
    write predictions to output_path.

    Output columns: article_id, text_excerpt, predicted_label, predicted_probability.
    text_excerpt is the first 200 characters of the article text.
    """
    # Load model and tokenizer once
    model, tokenizer = load_classifier(model_hub_id)
    model.eval() # Set model to evaluation mode

    # Read the CSV with pandas
    df = pd.read_csv(csv_path)

    results = []

    # Iterate over rows, calling predict() on the `text` column
    for index, row in df.iterrows():
        text = str(row['text'])
        label, prob = predict(text, model, tokenizer)

        # Build the result row
        results.append({
            "article_id": row['article_id'],
            "text_excerpt": text[:200], # First 200 characters
            "predicted_label": label,
            "predicted_probability": prob
        })

    # Build a DataFrame with the four output columns
    output_df = pd.DataFrame(results)

    # Write to output_path with index=False
    output_df.to_csv(output_path, index=False)


def main() -> None:
    """Read env vars; orchestrate."""
    load_dotenv()  # loads .env if present

    model_hub_id = os.environ.get("MODEL_HUB_ID")
    if not model_hub_id:
        raise SystemExit(
            "MODEL_HUB_ID is not set. Either set it in your environment or copy "
            ".env.example to .env and fill in your Hugging Face Hub model id."
        )

    corpus_path = os.environ.get("CORPUS_PATH", "data/tech_news_articles.csv")
    output_path = os.environ.get("OUTPUT_PATH", "predictions.csv")

    apply_to_corpus(corpus_path, model_hub_id, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()