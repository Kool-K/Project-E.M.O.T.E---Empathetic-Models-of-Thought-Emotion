# src/model_training/train_model.py
# --- THIS FILE IS MODIFIED ---

from datasets import load_dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
import torch

print("Starting model training process...")

# --- 1. Load the public dataset ---
print("Loading 'dair-ai/emotion' dataset...")
# This dataset has 6 labels: 0: sadness, 1: joy, 2: love, 3: anger, 4: fear, 5: surprise
dataset = load_dataset("dair-ai/emotion")

# --- 2. Load tokenizer ---
tokenizer_name = "distilbert-base-uncased"
tokenizer = DistilBertTokenizerFast.from_pretrained(tokenizer_name)

# --- 3. Tokenize the dataset ---
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

print("Tokenizing dataset...")
tokenized_datasets = dataset.map(tokenize_function, batched=True)

# We only need the 'train' split for training
train_dataset = tokenized_datasets["train"]
train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

print(f"Dataset loaded and tokenized. Training with {len(train_dataset)} examples.")

# --- 4. Load model with the correct number of labels ---
model = DistilBertForSequenceClassification.from_pretrained(
    tokenizer_name, 
    num_labels=6  # <--- MODIFIED: We now have 6 labels
)

# --- 5. Training arguments ---
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=16,  # Increased batch size for faster training
    num_train_epochs=3,
    logging_dir="./logs",
    logging_steps=100,
    save_steps=500,
    save_total_limit=2,
    learning_rate=2e-5,
    weight_decay=0.01,
    disable_tqdm=False,
    push_to_hub=False # Don't push to Hugging Face Hub
)

# --- 6. Initialize Trainer ---
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
    # We can add an eval_dataset here later if we want
)

# --- 7. Train the model ---
print("--- Starting Training ---")
trainer.train()
print("--- Training Complete ---")

# --- 8. Save the model and tokenizer ---
output_model_dir = "../chat_model"
model.save_pretrained(output_model_dir)
tokenizer.save_pretrained(output_model_dir)

print(f"Training complete! Model saved in {output_model_dir}")