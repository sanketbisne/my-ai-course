"""
Module 2 - Day 4: Fine-Tuning DistilBERT on Custom PyTorch Training Loop
-----------------------------------------------------------------------
This script demonstrates:
1. Building a custom PyTorch Dataset class.
2. Building a PyTorch Training Loop without Trainer API.
3. AdamW optimizer & linear learning rate scheduler.
4. Model checkpoint saving, loading, and custom inference.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW

# 1. Custom PyTorch Dataset
class CustomSupportTicketDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }

print("="*65)
print("[1] CUSTOM PYTORCH TRAINING LOOP DEMONSTRATION")
print("="*65)

# Dummy dataset: Support Ticket Classification (0 = Billing, 1 = Tech Support)
sample_texts = [
    "I was charged twice on my credit card statement.",
    "My WiFi router is blinking red and internet is offline.",
    "Please issue a refund for order 1042.",
    "Screen freezes whenever I open the mobile app.",
    "Where can I download my payment invoice?",
    "Server returns 500 error code when logging in."
]
sample_labels = [0, 1, 0, 1, 0, 1]

model_ckpt = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt, token=False)
model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=2, token=False)

train_dataset = CustomSupportTicketDataset(sample_texts, sample_labels, tokenizer)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

optimizer = AdamW(model.parameters(), lr=2e-5)
epochs = 2
total_steps = len(train_loader) * epochs
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print(f"Training on device: {device}")
model.train()

for epoch in range(epochs):
    total_loss = 0.0
    for step, batch in enumerate(train_loader):
        optimizer.zero_grad()
        
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{epochs} - Average Loss: {avg_loss:.4f}")

# Save Checkpoint
save_path = "./custom_distilbert_checkpoint"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"\nModel & Tokenizer successfully saved to '{save_path}'!")
