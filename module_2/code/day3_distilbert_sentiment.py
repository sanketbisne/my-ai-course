"""
Module 2 - Day 3: Fine-Tuning DistilBERT on IMDb Sentiment Analysis
--------------------------------------------------------------------
This script demonstrates:
1. Loading DistilBERT pretrained architecture & tokenizer.
2. Tokenizing dataset & using DataCollatorWithPadding.
3. Training & Validation using Hugging Face Trainer API.
4. Evaluation with Accuracy & F1 metric.
5. Saving, loading, and inference.
"""

import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding
)
from datasets import Dataset

print("="*65)
print("[1] DISTILBERT SEQUENCE CLASSIFICATION FINE-TUNING")
print("="*65)

# 1. Create synthetic dataset for immediate standalone execution
train_data = {
    "text": [
        "This movie was absolute perfection! Highly recommended.",
        "Worst film I have ever seen. Waste of time and money.",
        "Amazing acting, stunning visuals, and great story.",
        "Terrible plot, boring characters, and awful direction.",
        "I loved every single minute of this masterpiece!",
        "Horrible experience, I walked out of the theater early."
    ],
    "label": [1, 0, 1, 0, 1, 0] # 1 = Positive, 0 = Negative
}

dataset = Dataset.from_dict(train_data)
print(f"Sample Dataset Size: {len(dataset)}")

# 2. Tokenizer setup
model_ckpt = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt, token=False)

def preprocess_function(examples):
    return tokenizer(examples["text"], truncation=True, padding=False)

tokenized_dataset = dataset.map(preprocess_function, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 3. Model setup
model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=2, token=False)

# 4. Evaluation metric function
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = (preds == labels).mean()
    return {"accuracy": acc}

# 5. Training Arguments
training_args = TrainingArguments(
    output_dir="./distilbert_sentiment_output",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=1,
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    eval_dataset=tokenized_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# 6. Train model
print("\nStarting DistilBERT Fine-Tuning...")
trainer.train()

# 7. Inference test
print("\n" + "="*65)
print("[2] INFERENCE DEMONSTRATION")
print("="*65)

model.eval()

test_sentences = [
    "An extraordinary cinematic achievement!",
    "Unbearably dull and poorly written."
]

for sentence in test_sentences:
    inputs = tokenizer(sentence, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    pred_label_id = torch.argmax(logits, dim=-1).item()
    sentiment = "POSITIVE 😀" if pred_label_id == 1 else "NEGATIVE 😡"
    print(f"Text: '{sentence}' -> Sentiment: {sentiment}")
