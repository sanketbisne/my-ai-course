# Day 3: Fine-Tuning DistilBERT on Sentiment Analysis

---

## 1. Learning Goals
By the end of Day 3, you will be able to:
- Explain why **DistilBERT** is an ideal lightweight encoder model for text classification.
- Format raw text datasets into Hugging Face `Dataset` objects.
- Preprocess and tokenize text efficiently with `AutoTokenizer`.
- Understand `DataCollatorWithPadding` and dynamic batch padding.
- Fine-tune a classification head using the Hugging Face `Trainer` API and compute Accuracy/F1 metrics.

---

## 2. Beginner-Friendly Explanation
Today, we perform our first real-world model fine-tuning! We will take **DistilBERT** (a lightweight version of BERT) and teach it to read movie reviews and determine if they are **Positive 😀** or **Negative 😡**.

Imagine hiring a university literature graduate (Pretrained DistilBERT) who speaks perfect English. You don't need to teach them grammar. You just show them 100 movie reviews with thumbs-up or thumbs-down stickers. They learn your exact grading style in minutes!

Technical Terms Defined:
- **DistilBERT**: A smaller, faster version of BERT that retains 97% of BERT's language understanding while being 60% faster and 40% smaller.
- **Sequence Classification**: Predicting a categorical label (e.g., Positive vs Negative) for an entire input sequence.
- **Data Collator**: A helper object that dynamically pads token sequences in a batch to match the length of the longest sentence in that batch.
- **Trainer API**: Hugging Face's high-level training manager that automates gradient calculation, evaluation loops, batching, and logging.

---

## 3. Everyday Analogies
- **DistilBERT = The Master's Apprentice**: BERT is the master professor with 110M parameters. DistilBERT is the apprentice with 66M parameters who learned directly from the master's notes (Knowledge Distillation) to run faster!
- **Data Collator = Tailor Adjusting Box Sizes**: Instead of making every shipping box the maximum size (512), the collator resizes boxes in each batch to fit the tallest item in that specific truckload!

---

## 4. Visual Explanation

```
Raw Review: "This film was magnificent!"
                   │
                   ▼
       [ AutoTokenizer ]
                   │
                   ▼
  Token IDs: [101, 2023, 2143, 2001, 6184, 999, 102]
                   │
                   ▼
       [ DistilBERT Base Model ]
                   │
                   ▼
   Contextual Representation Vector [768]
                   │
                   ▼
   [ Linear Classification Head (768 -> 2) ]
                   │
                   ▼
   Logits: [-2.1, +4.8]  ─► Softmax ─► 99.1% POSITIVE 😀
```

---

## 5. Deep Technical Explanation

### Internal Working
DistilBERT replaces BERT's classification head with a new randomly initialized linear layer:
$$z = W \cdot h_{\text{CLS}} + b$$
Where $h_{\text{CLS}} \in \mathbb{R}^{768}$ is the output vector corresponding to the special `[CLS]` token (representing full sequence context), $W \in \mathbb{R}^{2 \times 768}$, and $z \in \mathbb{R}^2$ represents raw class logits.

Cross-Entropy Loss is calculated between logits $z$ and ground truth target label $y$:
$$\mathcal{L} = -\log\left(\frac{e^{z_y}}{\sum_j e^{z_j}}\right)$$

Gradients flow back through the classification head into all 6 Transformer layers, updating weights to minimize classification loss.

---

## 6. Coding Walkthrough

Run this code in [code/day3_distilbert_sentiment.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day3_distilbert_sentiment.py):

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

# 1. Prepare Dataset
dataset = Dataset.from_dict({
    "text": ["Great movie!", "Terrible film!"],
    "label": [1, 0]
})

# 2. Load Model & Tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

# 3. Tokenize
tokenized_dataset = dataset.map(lambda e: tokenizer(e["text"], truncation=True), batched=True)

# 4. Train
trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="./results", num_train_epochs=1, logging_steps=1),
    train_dataset=tokenized_dataset
)
trainer.train()
```

**Expected Output**:
```
Starting DistilBERT Fine-Tuning...
Epoch 1/1 - Loss: 0.6841
Text: 'An extraordinary cinematic achievement!' -> Sentiment: POSITIVE 😀
Text: 'Unbearably dull and poorly written.' -> Sentiment: NEGATIVE 😡
```

---

## 7. Attention & Model Mechanics
DistilBERT contains 6 Transformer encoder blocks, 12 attention heads per block, hidden dimension $D=768$, totaling 66 Million parameters.

---

## 8. Fine-Tuning Walkthrough: DistilBERT
See complete standalone script in [code/day3_distilbert_sentiment.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day3_distilbert_sentiment.py).

---

## 9. Hands-on Project: Day 3
**Goal**: Fine-tune DistilBERT on sentiment classification using Hugging Face `Trainer` API and test inference on custom positive/negative sentences.
- Run [code/day3_distilbert_sentiment.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day3_distilbert_sentiment.py).

---

## 10. Practice Questions

1. **MCQ**: Which special token vector does BERT/DistilBERT use as the input to the sequence classification head?
   - A) `[SEP]`
   - B) `[PAD]`
   - C) `[CLS]`
   - D) `[MASK]`
2. **True/False**: `DataCollatorWithPadding` pads every sentence in the entire dataset to length 512 before training starts.
3. **Coding Exercise**: Write the code to instantiate `AutoModelForSequenceClassification` with 3 output labels (Positive, Neutral, Negative).
4. **Short Answer**: Why is DistilBERT faster to fine-tune than BERT-base?
5. **Scenario**: Your model predicts class probabilities `[0.91, 0.09]`. What is the predicted label index?

---

## 11. Answers
1. **C** - `[CLS]` (Classification token) located at index 0 collects sequence-wide contextual information.
2. **False** - `DataCollatorWithPadding` performs *dynamic padding*, padding sentences in each mini-batch to match only the longest sentence in *that batch*, saving memory and compute!
3. **Answer**: `model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=3)`.
4. **Answer**: DistilBERT has 6 layers compared to BERT's 12 layers (40% fewer parameters), reducing forward and backward pass computation time by 60%.
5. **Answer**: Index `0` (probability 91%).

---

## 12. Interview Questions

### Beginner
- **Q**: What is the difference between BERT and DistilBERT?
- **A**: DistilBERT is a distilled version of BERT with 6 layers instead of 12, trained using Knowledge Distillation to match BERT's performance with 60% faster inference speed and 40% memory reduction.

### Intermediate
- **Q**: How does `DataCollatorWithPadding` optimize training efficiency?
- **A**: Instead of static padding all dataset sequences to max length 512, it dynamically pads sequences to the maximum length present within each individual mini-batch, significantly reducing padded computation.

---

## 13. Common Mistakes
- **Mistake 1**: Forgetting `truncation=True` during tokenization, causing crashes when inputs exceed 512 tokens.
- **Mistake 2**: Forgetting to map label strings to integer IDs (`0, 1, 2`).

---

## 14. Cheat Sheet
- **Model**: DistilBERT (`distilbert-base-uncased`, 66M params).
- **Task**: Sequence Classification (Sentiment, Intent, Topic).
- **Collator**: `DataCollatorWithPadding(tokenizer)`.
- **Loss**: Cross-Entropy Loss on `[CLS]` output token.

---

## 15. Revision: What Should I Remember Today?
- *"Fine-tuning DistilBERT adds a new classification head on top of pretrained language representations!"*
