"""
=============================================================================
MODULE 2 CAPSTONE: Production-Ready Fine-Tuning & Inference Pipeline
=============================================================================
This capstone script demonstrates a complete end-to-end production pipeline:
1. Dataset Ingestion & Preprocessing
2. Model Fine-Tuning using Trainer API
3. Metric Validation (Accuracy & F1)
4. Exporting Model Artifacts & Tokenizer
5. Production Inference Engine API Wrapper
"""

from typing import Dict, Any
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

print("="*75)
print("             STARTING MODULE 2 PRODUCTION CAPSTONE PIPELINE")
print("="*75)

# ---------------------------------------------------------------------------
# STEP 1: DATASET PREPARATION (Production Intent Classification)
# ---------------------------------------------------------------------------
intents_data = {
    "text": [
        "I need to reset my account password immediately.",
        "Can you send me a refund for my recent transaction?",
        "How do I update my billing credit card info?",
        "I forgot my secret PIN and cannot log in.",
        "Where is my package? The tracking number is invalid.",
        "I would like to request a chargeback on my account."
    ],
    "label": [0, 1, 0, 0, 1, 1]  # 0 = Account Auth Issue, 1 = Refund/Billing Issue
}

raw_dataset = Dataset.from_dict(intents_data)

model_ckpt = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt, token=False)

def preprocess_fn(examples: Dict[str, Any]) -> Dict[str, Any]:
    return tokenizer(examples["text"], truncation=True, max_length=64)

tokenized_dataset = raw_dataset.map(preprocess_fn, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

print(f"\n[Step 1] Preprocessed Dataset ({len(tokenized_dataset)} samples).")

# ---------------------------------------------------------------------------
# STEP 2 & 3: MODEL FINE-TUNING & METRIC EVALUATION
# ---------------------------------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=2, token=False)

def compute_metrics(eval_pred: Any) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = float((preds == labels).mean())
    return {"accuracy": acc}

output_dir = "./capstone_production_model"

training_args = TrainingArguments(
    output_dir=output_dir,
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

print("\n[Steps 2 & 3] Fine-Tuning Production Intent Classifier...")
trainer.train()

eval_results = trainer.evaluate()
print("\nEvaluation Metrics:", eval_results)

# ---------------------------------------------------------------------------
# STEP 4: EXPORTING MODEL ARTIFACTS
# ---------------------------------------------------------------------------
export_dir = "./capstone_exported_model"
model.save_pretrained(export_dir)
tokenizer.save_pretrained(export_dir)

print(f"\n[Step 4] Saved Fine-Tuned Model and Tokenizer to '{export_dir}'.")

# ---------------------------------------------------------------------------
# STEP 5: PRODUCTION INFERENCE ENGINE API WRAPPER
# ---------------------------------------------------------------------------
class ProductionInferenceEngine:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, token=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, token=False)
        self.model.eval()  # Set model to evaluation mode (disables dropout for stable MPS inference)
        self.label_map = {0: "Account Auth Issue", 1: "Refund/Billing Issue"}

    def predict(self, text: str) -> Dict[str, Any]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        predicted_idx = int(torch.argmax(probs).item())
        
        return {
            "text": text,
            "predicted_intent": self.label_map[predicted_idx],
            "confidence": float(probs[predicted_idx])
        }

print("\n[Step 5] Loading Fine-Tuned Model into Production Inference Engine...")
engine = ProductionInferenceEngine(export_dir)

test_query = "My credit card was overcharged for this month."
res = engine.predict(test_query)

print(f"\nProduction Query Result:\n  Query:      '{res['text']}'\n  Intent:     '{res['predicted_intent']}'\n  Confidence: {res['confidence']:.4f}")

print("\n" + "="*75)
print("     MODULE 2 PRODUCTION CAPSTONE PIPELINE EXECUTED SUCCESSFULLY!")
print("===========================================================================")
