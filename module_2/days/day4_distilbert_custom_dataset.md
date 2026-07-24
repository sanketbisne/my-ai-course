# Day 4: Fine-Tuning DistilBERT on Custom PyTorch Training Loops

---

## 1. Learning Goals
By the end of Day 4, you will be able to:
- Construct a custom PyTorch `Dataset` class to ingest proprietary CSV/JSON datasets.
- Build a full PyTorch training loop from scratch without relying on Hugging Face's `Trainer` API.
- Use `AdamW` optimizer and learning rate schedulers with warmup steps.
- Apply **Gradient Clipping** to prevent exploding gradients.
- Save and reload model checkpoints manually using `save_pretrained` and `from_pretrained`.

---

## 2. Beginner-Friendly Explanation
On Day 3, we used Hugging Face's `Trainer` API, which automates training like an automatic transmission car. Today, we learn how to drive **manual transmission**!

Building a custom PyTorch training loop gives you 100% control over every step:
1. **Dataset**: Custom logic that loads raw text files from your hard drive.
2. **DataLoader**: Grabs mini-batches of reviews and passes them to the GPU.
3. **Forward Pass**: Passes input tokens through the model to calculate loss.
4. **Backward Pass (`loss.backward()`)**: Calculates gradient corrections.
5. **Optimizer Step (`optimizer.step()`)**: Updates model weights to make fewer mistakes.

Technical Terms Defined:
- **PyTorch Dataset**: An object that implements `__len__()` (number of items) and `__getitem__(idx)` (returns item at index `idx`).
- **DataLoader**: A PyTorch iterator that handles batching, shuffling, and multi-threaded data loading.
- **AdamW**: Adaptive Moment Estimation with Weight Decay—the gold-standard optimizer for Transformer models.
- **Gradient Clipping**: Capping gradient values to a maximum limit (e.g., `max_norm=1.0`) so model weights don't explode.

---

## 3. Everyday Analogies
- **Trainer API vs Custom Loop = Automatic vs Manual Transmission**:
  - Trainer API is an automatic car—easy and convenient.
  - Custom PyTorch loop is a manual car—you control exact gear shifts, custom loss functions, and multi-task learning!
- **Gradient Clipping = Emergency Speed Governor**: If a truck starts going 200 mph downhill (exploding gradients), the speed governor caps its speed to 60 mph (`max_norm=1.0`) so it doesn't crash!

---

## 4. Visual Explanation

```
       [ Custom PyTorch Dataset ]
                   │
                   ▼
      [ PyTorch DataLoader (Batch=2) ]
                   │
                   ▼
┌─────────────────────────────────────────────────────┐
│  PYTORCH TRAINING LOOP (Epoch 1..N)                 │
│                                                     │
│  1. Forward Pass: logits, loss = model(inputs)      │
│  2. Backward Pass: loss.backward()                  │
│  3. Clip Gradients: clip_grad_norm_(max_norm=1.0)  │
│  4. Optimizer Step: optimizer.step()                │
│  5. Scheduler Step: scheduler.step()                │
│  6. Zero Gradients: optimizer.zero_grad()           │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
             [ Save Checkpoint (.bin / .safetensors) ]
```

---

## 5. Deep Technical Explanation

### Why AdamW over Standard SGD?
Standard Stochastic Gradient Descent (SGD) uses a single global learning rate for all parameters.
Transformers have millions of parameters across different layers:
- **AdamW** maintains running estimates of both the first moment (mean) $m_t$ and second moment (uncentered variance) $v_t$ for each individual weight:
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
  $$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t - \eta \lambda \theta_t$$
  Where $\lambda$ is weight decay, preventing overfitting by shrinking weights toward zero.

---

## 6. Coding Walkthrough

Run this code in [code/day4_distilbert_custom_classification.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day4_distilbert_custom_classification.py):

```python
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

class CustomDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts, self.labels, self.tokenizer = texts, labels, tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], truncation=True, max_length=64, padding="max_length", return_tensors="pt")
        return {"input_ids": enc["input_ids"].squeeze(0), "labels": torch.tensor(self.labels[idx])}

# Training Loop Core
optimizer = AdamW(model.parameters(), lr=2e-5)
model.train()

for epoch in range(2):
    for batch in dataloader:
        optimizer.zero_grad()
        loss = model(input_ids=batch["input_ids"], labels=batch["labels"]).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
```

**Expected Output**:
```
Training on device: cpu (or cuda)
Epoch 1/2 - Average Loss: 0.6912
Epoch 2/2 - Average Loss: 0.6750
Model & Tokenizer successfully saved to './custom_distilbert_checkpoint'!
```

---

## 7. Attention & PyTorch Mechanics
Custom PyTorch training loops allow inserting custom loss functions, multi-task heads, and intermediate layer outputs.

---

## 8. Fine-Tuning Walkthrough: Custom Loop
See full code implementation in [code/day4_distilbert_custom_classification.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day4_distilbert_custom_classification.py).

---

## 9. Hands-on Project: Day 4
**Goal**: Build a custom PyTorch Dataset and training loop with AdamW, learning rate scheduler, and checkpoint saving for a multi-class support ticket dataset.
- Execute [code/day4_distilbert_custom_classification.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day4_distilbert_custom_classification.py).

---

## 10. Practice Questions

1. **MCQ**: What happens if you forget to call `optimizer.zero_grad()` inside a PyTorch training loop?
   - A) PyTorch throws an exception
   - B) Gradients accumulate across batches, causing wrong parameter updates
   - C) Model weights are frozen
   - D) Learning rate drops to 0
2. **True/False**: `AdamW` decouples weight decay from gradient updates.
3. **Coding Exercise**: Write the PyTorch code line to clip gradients to a maximum norm of `1.0`.
4. **Short Answer**: What is the purpose of `__getitem__` in a PyTorch Dataset?
5. **Scenario**: Your custom training loss turns into `NaN` on step 10. How does gradient clipping help?

---

## 11. Answers
1. **B** - In PyTorch, `loss.backward()` *accumulates* (adds) gradients to `.grad` attributes by default. Failing to clear them with `zero_grad()` causes gradient values from previous batches to add up!
2. **True** - `AdamW` applies weight decay directly to weights rather than mixing it with adaptive moment estimates, leading to better generalization.
3. **Answer**: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
4. **Answer**: `__getitem__(self, idx)` defines how to retrieve and preprocess a single data sample given its numerical index `idx`.
5. **Answer**: Gradient clipping prevents gradient magnitudes from growing infinitely large (exploding gradients), which causes numerical overflow (`NaN`).

---

## 12. Interview Questions

### Beginner
- **Q**: Why call `model.train()` before training and `model.eval()` before evaluation?
- **A**: `model.train()` enables training-specific layers like Dropout and BatchNorm update behaviors. `model.eval()` disables Dropout and freezes BatchNorm statistics so outputs remain deterministic during inference.

### Intermediate
- **Q**: Explain Gradient Accumulation in PyTorch custom training loops.
- **A**: Gradient Accumulation simulates larger effective batch sizes on limited GPU memory by running multiple forward/backward steps, accumulating gradients over $K$ mini-batches before executing a single `optimizer.step()`.

---

## 13. Common Mistakes
- **Mistake 1**: Forgetting `optimizer.zero_grad()`, leading to accumulating gradients and model divergence.
- **Mistake 2**: Forgetting `.squeeze(0)` when PyTorch Dataset returns single sample tensors, resulting in unexpected 3D input shapes.

---

## 14. Cheat Sheet
- **Dataset**: Class with `__len__` and `__getitem__`.
- **DataLoader**: Manages mini-batches (`batch_size`, `shuffle`).
- **Loop Steps**: `zero_grad()` $\rightarrow$ `forward()` $\rightarrow$ `backward()` $\rightarrow$ `clip_grad_norm_()` $\rightarrow$ `optimizer.step()`.

---

## 15. Revision: What Should I Remember Today?
- *"A PyTorch training loop requires zeroing gradients, computing loss, backpropagating, and stepping the optimizer!"*
