"""
Module 2 - Day 5: Fine-Tuning DistilGPT for Text Generation
------------------------------------------------------------
This script demonstrates:
1. Causal Language Modeling (CLM) fine-tuning with DistilGPT-2.
2. DataCollatorForLanguageModeling setup.
3. Text generation decoding strategies: Temperature, Top-K, Top-P (Nucleus), Repetition Penalty.
"""

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    Trainer, 
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from datasets import Dataset

print("="*65)
print("[1] DISTILGPT CAUSAL LANGUAGE MODEL FINE-TUNING")
print("="*65)

# Customer Support dialog prompt formatted text
corpus = [
    "Customer: How do I track my order? Agent: You can track your order in the Orders section of our website.",
    "Customer: Can I return a damaged item? Agent: Yes, we offer free returns within 30 days of purchase.",
    "Customer: What payment methods are accepted? Agent: We accept Visa, Mastercard, PayPal, and Apple Pay.",
    "Customer: How long does shipping take? Agent: Standard shipping takes 3-5 business days."
]

dataset = Dataset.from_dict({"text": corpus})

model_ckpt = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt, token=False)
tokenizer.pad_token = tokenizer.eos_token

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=128)

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

model = AutoModelForCausalLM.from_pretrained(model_ckpt, token=False)

training_args = TrainingArguments(
    output_dir="./distilgpt_clm_output",
    learning_rate=5e-5,
    per_device_train_batch_size=2,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=1,
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)

print("\nStarting DistilGPT Causal LM Fine-Tuning...")
trainer.train()

# Text Generation Decoding Demonstration
print("\n" + "="*65)
print("[2] GENERATION DECODING STRATEGIES")
print("="*65)

model.eval()

prompt = "Customer: How do I track my order? Agent:"
input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)

# Generation 1: Greedy Decoding
output_greedy = model.generate(input_ids, max_new_tokens=30, pad_token_id=tokenizer.eos_token_id)

# Generation 2: Sampling with Temperature + Top-K + Top-P (Nucleus Sampling)
output_sampled = model.generate(
    input_ids,
    max_new_tokens=30,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.2,
    pad_token_id=tokenizer.eos_token_id
)

print(f"Prompt: '{prompt}'\n")
print("Greedy Generated Text:\n", tokenizer.decode(output_greedy[0], skip_special_tokens=True))
print("\nSampled Generated Text (Temp=0.7, Top-K=50, Top-P=0.9):\n", tokenizer.decode(output_sampled[0], skip_special_tokens=True))
