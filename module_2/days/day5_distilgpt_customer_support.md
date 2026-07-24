# Day 5: Fine-Tuning DistilGPT for Causal Language Generation

---

## 1. Learning Goals
By the end of Day 5, you will be able to:
- Explain **Causal Language Modeling (CLM)** and autoregressive text generation.
- Format custom conversational dialog prompts for fine-tuning decoder models.
- Configure `DataCollatorForLanguageModeling` with `mlm=False`.
- Understand and control generation parameters: **Temperature**, **Top-$k$**, **Top-$p$ (Nucleus Sampling)**, and **Repetition Penalty**.
- Fine-tune DistilGPT-2 and generate fluent customer support responses.

---

## 2. Beginner-Friendly Explanation
Over the past two days, we worked with Encoder models (BERT/DistilBERT) that read text to classify it. Today, we switch to **Decoder models (DistilGPT-2)** that **WRITE text**!

A Decoder model works like an advanced auto-complete on your smartphone keyboard:
- Given the prompt *"Customer: How do I track my order? Agent:"*, the model calculates probability scores for every word in its dictionary to pick the best next word (e.g., *"You"*).
- Then it feeds *"You"* back into itself and predicts the next word (e.g., *"can"*), continuing word-by-word until the sentence finishes!

Technical Terms Defined:
- **Causal Language Modeling (CLM)**: Training a model to predict token $t_{n+1}$ given preceding tokens $t_1, \dots, t_n$.
- **Temperature**: A knob that controls randomness. Low temperature (0.2) makes text predictable; high temperature (1.2) makes text creative!
- **Top-$k$ Sampling**: Restricting token selection to the top $k$ highest-probability candidate words.
- **Top-$p$ (Nucleus) Sampling**: Restricting token selection to the smallest pool of words whose cumulative probability reaches percentage $p$ (e.g., 90%).

---

## 3. Everyday Analogies
- **Greedy Search vs Top-$p$ Sampling**:
  - *Greedy Search* is like ordering the exact same vanilla ice cream every day because it has the #1 highest popularity score.
  - *Top-$p$ Sampling* is like looking at the top 90% of popular ice cream flavors on the menu and picking one with a bit of randomness so dessert is exciting!

---

## 4. Visual Explanation

```
Prompt: "Customer: Where is my package? Agent:"
                          │
                          ▼
            [ DistilGPT-2 Decoder Model ]
                          │
                          ▼
       Next Word Probability Distribution:
       ┌──────────┬─────────────┐
       │ Word     │ Probability │
       ├──────────┼─────────────┤
       │ "Your"   │   72.4%     │ ◄── Selected by Top-k / Top-p
       │ "We"     │   18.1%     │
       │ "I"      │    5.2%     │
       └──────────┴─────────────┘
                          │
                          ▼
New Prompt: "Customer: Where is my package? Agent: Your"
                          │
            (Repeats until EOS token generated)
```

---

## 5. Deep Technical Explanation

### Sampling Parameters & Math

#### 1. Temperature ($T$)
Modifies logits $z_i$ prior to Softmax:
$$P(i) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$
- As $T \to 0$, distribution becomes extremely sharp (Greedy selection).
- As $T \to \infty$, distribution becomes uniform (pure random noise).

#### 2. Top-$p$ (Nucleus Sampling)
Finds the smallest set of tokens $V^{(p)} \subset V$ such that:
$$\sum_{x \in V^{(p)}} P(x | x_{<t}) \ge p$$
Tokens outside $V^{(p)}$ are discarded, and remaining probabilities are renormalized.

---

## 6. Coding Walkthrough

Run this code in [code/day5_distilgpt_text_generation.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day5_distilgpt_text_generation.py):

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

# 1. Setup Causal Data Collator
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 2. Generation with Sampling Parameters
model = AutoModelForCausalLM.from_pretrained("distilgpt2")
inputs = tokenizer("Customer: How do I track my order? Agent:", return_tensors="pt")

output = model.generate(
    inputs.input_ids,
    max_new_tokens=30,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.2
)

print(tokenizer.decode(output[0], skip_special_tokens=True))
```

**Expected Output**:
```
Prompt: 'Customer: How do I track my order? Agent:'
Sampled Generated Text (Temp=0.7, Top-K=50, Top-P=0.9):
Customer: How do I track my order? Agent: You can track your order in the Orders section of our website.
```

---

## 7. Attention & Causal Mask Mechanics
DistilGPT-2 uses 6 decoder layers with causal masking (lower triangular matrix), ensuring position $t$ cannot attend to position $t+1$.

---

## 8. Fine-Tuning Walkthrough: DistilGPT-2
See complete script in [code/day5_distilgpt_text_generation.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day5_distilgpt_text_generation.py).

---

## 9. Hands-on Project: Day 5
**Goal**: Fine-tune DistilGPT-2 on customer support dialog pairs and evaluate greedy vs top-$p$ nucleus sampling generation.
- Execute [code/day5_distilgpt_text_generation.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day5_distilgpt_text_generation.py).

---

## 10. Practice Questions

1. **MCQ**: What setting must be used for `mlm` in `DataCollatorForLanguageModeling` when fine-tuning Causal GPT models?
   - A) `mlm=True`
   - B) `mlm=False`
   - C) `mlm="bert"`
   - D) `mlm=None`
2. **True/False**: Higher temperature values (e.g., $T = 1.5$) make text generation more deterministic and conservative.
3. **Coding Exercise**: Write the argument to enable Nucleus Sampling with top 90% cumulative probability in `model.generate()`.
4. **Short Answer**: What problem does `repetition_penalty > 1.0` solve?
5. **Scenario**: Your fine-tuned LLM loops infinitely repeating `"the the the the"`. How do you fix it?

---

## 11. Answers
1. **B** - `mlm=False` (Masked Language Modeling is for BERT; GPT uses Causal Language Modeling).
2. **False** - Higher temperature flattens probability distributions, increasing randomness and creativity. Lower temperature ($T \to 0$) makes text deterministic.
3. **Answer**: `do_sample=True, top_p=0.9`.
4. **Answer**: `repetition_penalty > 1.0` discounts logits of tokens that have already been generated, preventing repetitive loops.
5. **Answer**: Set `repetition_penalty=1.2` and use Top-$p$ sampling (`do_sample=True, top_p=0.9, top_k=50`).

---

## 12. Interview Questions

### Beginner
- **Q**: What is the difference between Causal Language Modeling (CLM) and Masked Language Modeling (MLM)?
- **A**: CLM trains models (like GPT) to predict the next token given left-side context only using causal masks. MLM trains models (like BERT) to predict randomly masked tokens using bidirectional left-and-right context.

### Intermediate
- **Q**: Explain how Top-$p$ (Nucleus) Sampling dynamically adjusts candidate vocabulary size compared to Top-$k$ Sampling.
- **A**: Top-$k$ fixes the candidate pool size to $k$ words regardless of confidence. Top-$p$ dynamically expands or shrinks the pool size so total cumulative probability equals $p$ (e.g., 90%), selecting fewer words when confidence is high and more words when confidence is low.

---

## 13. Common Mistakes
- **Mistake 1**: Forgetting to set `tokenizer.pad_token = tokenizer.eos_token` for GPT models.
- **Mistake 2**: Using `do_sample=False` while passing `temperature` or `top_p` arguments (sampling parameters are ignored unless `do_sample=True`).

---

## 14. Cheat Sheet
- **Task**: Causal Language Modeling (CLM).
- **Collator**: `DataCollatorForLanguageModeling(tokenizer, mlm=False)`.
- **Generation**: `temperature` (randomness), `top_k` (top count), `top_p` (top cumulative prob), `repetition_penalty`.

---

## 15. Revision: What Should I Remember Today?
- *"Decoder LLMs generate text token-by-token using causal masking and sampling controls!"*
