# Day 1: Coding Scaled Dot-Product Attention from Scratch

---

## 1. Learning Goals
By the end of Day 1, you will be able to:
- Explain how attention dynamically recalculates word importance.
- Derive the mathematical formula for Scaled Dot-Product Attention.
- Understand Query ($Q$), Key ($K$), and Value ($V$) projections.
- Code Scaled Dot-Product Attention from scratch using pure PyTorch tensors.
- Verify tensor dimensions across matrix multiplication and Softmax scaling steps.

---

## 2. Beginner-Friendly Explanation
Imagine you are at a party with 10 people talking at once. You cannot listen to everyone equally. Your brain naturally turns up the volume on the person talking to you and turns down the background noise.

**Attention** is the exact same mechanism for AI models!

When an AI model reads a sentence like *"The bank of the river"*, it needs to decide how much focus the word *"bank"* should place on *"river"*.

Technical Terms Defined:
- **Query ($Q$)**: The question vector asking, *"What information am I looking for?"*
- **Key ($K$)**: The label vector advertising, *"What content do I contain?"*
- **Value ($V$)**: The actual information vector passed forward.
- **Scaled Dot-Product**: Multiplying $Q$ and $K^T$, then dividing by $\sqrt{d_k}$ so numbers don't get too large!

---

## 3. Everyday Analogies
- **Filing Cabinet Search**:
  - $Q$ = The search label on your sticky note (`"Tax receipts"`).
  - $K$ = The tab labels on all folders in the cabinet (`"Taxes 2023"`, `"Medical"`, `"Recipes"`).
  - $Q \cdot K$ = How closely your note matches each folder label.
  - $V$ = The actual documents inside the folder you pull out!

---

## 4. Visual Explanation

```
Input Tokens: "Learning" "AI" "is" "fun"
                 │        │    │    │
Projections:    ┌┴┐      ┌┴┐  ┌┴┐  ┌┴┐
                │Q│      │K│  │V│  │V│
                └┬┘      └┬┘  └┬┘  └┬┘
                 └────────┼────┘
                          ▼
            Dot Product Similarity Score (Q × K^T)
                          ▼
             Scale by 1 / √(d_k)
                          ▼
             Softmax (Probabilities sum to 1.0)
                          ▼
             Weighted Sum (Attention Weights × V)
                          ▼
            Contextual Output Matrix
```

---

## 5. Deep Technical Explanation

### Internal Working & Mathematical Intuition
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

1. **Similarity Score**: Matrix multiplication $Q K^T$ computes dot products between every pair of Query and Key vectors. Higher dot product = higher geometric alignment = greater relevance.
2. **Scaling Factor $\sqrt{d_k}$**: As vector dimension $d_k$ grows large, dot product variance grows proportionally to $d_k$. Without scaling, large magnitude scores push Softmax into saturation regions where gradients become near zero ($\approx 0$), causing vanishing gradients during backpropagation.
3. **Softmax Normalization**: $\text{Softmax}(S_{ij}) = \frac{e^{S_{ij}}}{\sum_k e^{S_{ik}}}$ converts raw scores into a probability distribution where every row sums to $1.0$.

### Complexity & Memory Profile
- **Time Complexity**: $O(N^2 \cdot d)$ where $N$ is sequence length and $d$ is vector dimension.
- **Memory Usage**: $O(N^2)$ to store the $N \times N$ attention weight matrix.

---

## 6. Coding Walkthrough

Run this code in [code/day1_scaled_dot_attention.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day1_scaled_dot_attention.py):

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output, attn_weights

# Explanation:
# Line 5: Extract key dimension size d_k.
# Line 6: Matrix multiply Q by K transposed, scale by sqrt(d_k).
# Line 7: Apply Softmax along the last dimension so row weights sum to 1.0.
# Line 8: Multiply attention weights by Value matrix V to produce context output.
```

**Expected Output**:
```
Input Matrix X Shape: torch.Size([1, 3, 4])
Softmax Attention Weights (Sum across each row = 1.0):
[[0.7311 0.0024 0.2665]
 [0.1821 0.7991 0.0188]
 [0.0912 0.1141 0.7947]]
Contextual Output Tensor Shape: torch.Size([1, 3, 4])
```

### Common Errors & Debugging Tips
- **Error**: `RuntimeError: Expected size for first matrix...`
- **Fix**: Ensure Key matrix $K$ is transposed on the last two dimensions (`K.transpose(-2, -1)`) so inner matrix dimensions match $[N, d_k] \times [d_k, N] = [N, N]$.

---

## 7. Attention Coding
See complete standalone PyTorch implementation in [code/day1_scaled_dot_attention.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day1_scaled_dot_attention.py).

---

## 8. Fine-Tuning Walkthroughs
Today focuses on building attention foundation from scratch. Fine-tuning models begins on Day 3!

---

## 9. Hands-on Project: Day 1
**Goal**: Implement `ScaledDotProductAttention` class in PyTorch with optional masking support and shape validation.
- Open [code/day1_scaled_dot_attention.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day1_scaled_dot_attention.py) and execute it.

---

## 10. Practice Questions

1. **MCQ**: What is the shape of the raw attention scores matrix $Q K^T$ for a sequence of 10 tokens?
   - A) $[10, 512]$
   - B) $[10, 10]$
   - C) $[512, 512]$
   - D) $[1, 10]$
2. **True/False**: Dividing attention scores by $\sqrt{d_k}$ changes the relative order of attention weights.
3. **Coding Exercise**: Write a 1-line PyTorch statement to compute scaled dot product scores between $Q$ and $K$.
4. **Short Answer**: Why must Softmax be applied across `dim=-1`?
5. **Scenario**: A sequence has length 4,096. Why does self-attention consume significant GPU memory?

---

## 11. Answers
1. **B** - $Q K^T$ multiplies $[10, d_k] \times [d_k, 10] = [10, 10]$.
2. **False** - Division by a positive constant scales magnitudes linearly, preserving relative ordering while keeping values in a stable range.
3. **Answer**: `scores = torch.matmul(Q, K.transpose(-2, -1)) / (Q.size(-1) ** 0.5)`.
4. **Answer**: Softmax across `dim=-1` normalizes each token's attention scores across all candidate source tokens so that weights sum to $1.0$.
5. **Answer**: Self-attention memory scales quadratically $O(N^2)$. For $N=4,096$, the score matrix contains $4096 \times 4096 = 16.7 \text{ Million floats}$ per head per layer.

---

## 12. Interview Questions

### Beginner
- **Q**: What are Query, Key, and Value in self-attention?
- **A**: Query represents the current token searching for context, Key represents candidate tokens advertising their content, and Value represents the actual feature payload transferred.

### Intermediate
- **Q**: Explain vanishing gradients in unscaled dot-product attention.
- **A**: For large $d_k$, dot products become large, pushing Softmax output values near 0 or 1 where gradients $\frac{\partial \text{Softmax}}{\partial z}$ approach 0, stopping model learning.

### Advanced / Coding
- **Q**: Implement Scaled Dot-Product Attention in PyTorch supporting 4D tensors `[batch, heads, seq_len, d_k]`.

---

## 13. Common Mistakes
- **Mistake 1**: Forgetting to scale by $\sqrt{d_k}$, causing unstable loss during training.
- **Mistake 2**: Applying Softmax along column dimension instead of row dimension.

---

## 14. Cheat Sheet
- **Formula**: $\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$
- **Complexity**: Time $O(N^2 d)$, Space $O(N^2)$.
- **Scaling**: Prevents vanishing Softmax gradients.

---

## 15. Revision: What Should I Remember Today?
- *"Attention multiplies Queries and Keys to create a map of probabilities that mixes Values!"*
