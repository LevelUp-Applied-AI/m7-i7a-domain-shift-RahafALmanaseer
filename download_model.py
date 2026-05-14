import os
from dotenv import load_dotenv
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load environment variables from .env file
load_dotenv()

# Retrieve Model ID from environment variables
MODEL_HUB_ID = os.environ.get("MODEL_HUB_ID")
if not MODEL_HUB_ID:
    raise ValueError("MODEL_HUB_ID not found in .env file. Please check your configuration.")

print(f"Loading model from Hugging Face Hub: {MODEL_HUB_ID}")

try:
    # Load the model and tokenizer from Hugging Face
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_HUB_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_HUB_ID)

    # Create the 'model' directory if it doesn't exist
    if not os.path.exists("model"):
        os.makedirs("model")

    # Save model and tokenizer locally
    model.save_pretrained("./model")
    tokenizer.save_pretrained("./model")

    print("Model and tokenizer successfully loaded and saved to the './model/' directory.")
    print(f"Detected Labels (id2label): {model.config.id2label}")

except Exception as e:
    print(f"An error occurred during the download process: {e}")