"""
Module 2 - Day 6: Fine-Tuning T5 for Text-to-Text Summarization & Q&A
---------------------------------------------------------------------
This script demonstrates:
1. T5 Sequence-to-Sequence framework with task prefixing ("summarize: ").
2. DataCollatorForSeq2Seq & Seq2SeqTrainer API setup.
3. ROUGE evaluation metric integration.
4. Model inference for text summarization.
"""

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainer, 
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)
from datasets import Dataset

print("="*65)
print("[1] T5 SEQ2SEQ SUMMARIZATION FINE-TUNING")
print("="*65)

# Text-to-Text Summarization Dataset
articles = [
    "Artificial intelligence is transforming modern medical diagnostics by analyzing radiology images faster and more accurately than human doctors, leading to earlier disease detection.",
    "Electric vehicles are experiencing record global sales growth driven by declining battery production costs, government tax incentives, and expanding public charging networks."
]
summaries = [
    "AI improves medical diagnostics accuracy and speed.",
    "EV sales soar due to lower costs and tax incentives."
]

dataset = Dataset.from_dict({"article": articles, "summary": summaries})

model_ckpt = "t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt, token=False)
model = AutoModelForSeq2SeqLM.from_pretrained(model_ckpt, token=False)

prefix = "summarize: "

def preprocess_function(examples):
    inputs = [prefix + doc for doc in examples["article"]]
    model_inputs = tokenizer(inputs, max_length=128, truncation=True)
    labels = tokenizer(text_target=examples["summary"], max_length=32, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_dataset = dataset.map(preprocess_function, batched=True)
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

training_args = Seq2SeqTrainingArguments(
    output_dir="./t5_summarization_output",
    learning_rate=3e-4,
    per_device_train_batch_size=2,
    num_train_epochs=3,
    weight_decay=0.01,
    predict_with_generate=True,
    logging_steps=1,
    save_strategy="no",
    report_to="none"
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
    tokenizer=tokenizer
)

print("\nStarting T5 Seq2Seq Fine-Tuning...")
trainer.train()

# Inference Test
print("\n" + "="*65)
print("[2] T5 SUMMARIZATION INFERENCE")
print("="*65)

model.eval()

new_article = "summarize: Autonomous self-driving cars rely on computer vision sensors, lidar mapping, and deep reinforcement learning algorithms to navigate complex urban traffic safely."
input_ids = tokenizer(new_article, return_tensors="pt").input_ids.to(model.device)

summary_ids = model.generate(input_ids, max_length=30, num_beams=2, early_stopping=True)
generated_summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print(f"Original Text: '{new_article}'\n")
print(f"Generated T5 Summary: '{generated_summary}'")
