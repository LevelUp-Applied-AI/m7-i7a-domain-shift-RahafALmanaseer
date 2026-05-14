import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def load_model(model_path: str = "model"):
    """
    Load model and tokenizer from a local path. Default: 'model'.
    """
    print(f"Loading model from local path: {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.eval()
    return model, tokenizer

def run_against_set(adv_csv_path: str, model, tokenizer) -> pd.DataFrame:
    """
    Run the model on every row of adv_csv_path; return a DataFrame with all
    original columns plus predicted_label, predicted_probability, correct.

    Label names are read from model.config.id2label — do not hard-code.
    """
    df = pd.read_csv(adv_csv_path)
    results = []

    print(f"Running evaluation on {len(df)} examples...")

    for _, row in df.iterrows():
        text = str(row['text'])
        expected = str(row['expected_label']).strip().lower()

        # FIX: DistilBERT does not accept token_type_ids.
        # We explicitly set return_token_type_ids=False.
        inputs = tokenizer(
            text,
            truncation=True,
            max_length=128,
            return_tensors="pt",
            return_token_type_ids=False  # This line fixes the TypeError
        )

        # Inference
        with torch.no_grad():
            outputs = model(**inputs)

        # Calculate probabilities
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        conf, idx = torch.max(probabilities, dim=-1)

        # Map index to label using config.id2label
        predicted_label = model.config.id2label[idx.item()]
        predicted_prob = conf.item()

        # Check correctness (case-insensitive)
        is_correct = (predicted_label.strip().lower() == expected)

        # Append result
        result_entry = row.to_dict()
        result_entry["predicted_label"] = predicted_label
        result_entry["predicted_probability"] = round(predicted_prob, 4)
        result_entry["correct"] = is_correct
        results.append(result_entry)

    return pd.DataFrame(results)

def main() -> None:
    """Orchestrate; write results.csv."""
    adv_csv_path = "adversarial_set.csv"
    output_path = "results.csv"

    try:
        # Load model from local 'model' directory
        model, tokenizer = load_model("model")

        # Generate predictions
        results_df = run_against_set(adv_csv_path, model, tokenizer)

        # Save to CSV
        results_df.to_csv(output_path, index=False)
        print(f"Results successfully saved to {output_path}")

        # Display accuracy summary
        print("\nAccuracy Summary by Category:")
        summary = results_df.groupby("hypothesis_category")["correct"].mean()
        print(summary)
        print(f"\nOverall Accuracy: {results_df['correct'].mean():.2%}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()