from datasets import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
import torch

# --- 1. Prepare your data ---
data = [
    {"text": "I feel sad and lonely today.", "label": 0},   # 0 = sad
    {"text": "I'm anxious about exams.", "label": 1},       # 1 = anxious
    {"text": "I need some motivation.", "label": 2},        # 2 = motivational
    {"text": "Everything is fine.", "label": 3},            # 3 = neutral
]

dataset = Dataset.from_list(data)

# --- 2. Load tokenizer and encode dataset ---
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# Make PyTorch-friendly
tokenized_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

# --- 3. Load model ---
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", 
    num_labels=4
)

# --- 4. Training arguments (compatible with older versions) ---
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    logging_dir="./logs",
    logging_steps=2,
    save_steps=5,
    save_total_limit=2,
    learning_rate=2e-5,
    weight_decay=0.01,
    disable_tqdm=False
)

# --- 5. Initialize Trainer ---
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# --- 6. Train the model ---
trainer.train()

# --- 7. Save the model and tokenizer ---
model.save_pretrained("../chat_model")
tokenizer.save_pretrained("../chat_model")

print("Training complete! Model saved in ../chat_model")
