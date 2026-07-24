# Day 6: Multi-Head & Masked Attention — Parallel Perspectives & Causal Protection

---

## 1. Learning Goals
By the end of Day 6, you will be able to:
- Explain why a single attention head is insufficient for complex language understanding.
- Understand how **Multi-Head Attention** splits high-dimensional vectors into parallel representation subspaces.
- Define **Masked (Causal) Multi-Head Attention** and why it is essential for autoregressive generative models (GPT-4, Llama).
- Explain the role of lower-triangular masking ($-\infty$ fill before Softmax).
- Implement a complete Multi-Head Attention PyTorch module with causal masking support.

---

## 2. Beginner-Friendly Explanation
Yesterday, we learned how Self-Attention allows words to focus on each other. But what if a single word needs to focus on **multiple different things at the exact same time**?

Consider the sentence:
*"The **bank** approved the loan because **it** was financially stable."*

When processing the word **"it"**, the model needs to ask multiple questions simultaneously:
- **Head 1 (Grammar Question)**: *"What noun does 'it' refer to?"* $\rightarrow$ Focus on **"bank"**.
- **Head 2 (Action Question)**: *"What did 'it' do?"* $\rightarrow$ Focus on **"approved"**.
- **Head 3 (Description Question)**: *"What attribute describes 'it'?"* $\rightarrow$ Focus on **"stable"**.

If we only have **one** attention head, the model has to average all these answers together into one blurry blend. 

**Multi-Head Attention** gives the model multiple pairs of "eyes" (heads), allowing each head to focus on a different aspect of grammar, syntax, or meaning in parallel!

Immediate Jargon Definitions:
- **Multi-Head Attention (MHA)**: Running multiple independent attention mechanisms in parallel, each with its own projection weights ($W_Q, W_K, W_V$), and concatenating their results.
- **Causal Masking (Look-Ahead Masking)**: Hiding future words during text generation so the model cannot "cheat" by looking ahead at words it hasn't written yet.
- **Autoregressive Generation**: Generating text token by token, where each new token becomes part of the input for predicting the *next* token.

---

## 3. Everyday Analogies

### Analogy 1: Detective Panel vs Single Investigator
- **Single-Head Attention**: One detective investigating a crime scene trying to examine footprints, fingerprints, and financial records all at once.
- **Multi-Head Attention**: A team of specialized investigators: Detective A checks fingerprints, Detective B checks financial statements, Detective C checks alibis. They meet at the end and pool their reports together!

### Analogy 2: Exam Masking (No Peeking at Answers)
When taking a fill-in-the-blank test:
> *"The capital of France is ______."*
If the word "Paris" is already written on the paper ahead of you, and you hide it with a blank index card so you have to guess it based on prior words only, that index card is a **Causal Mask**!

---

## 4. Visual Explanation

### Multi-Head Attention Architecture

```
                      Input Vector X [seq_len, d_model]
                                     │
           ┌─────────────────────────┼─────────────────────────┐
           ▼                         ▼                         ▼
        Head 1                    Head 2                    Head h
  (Grammar Subspace)        (Semantic Subspace)       (Position Subspace)
  Q1, K1, V1 → Output 1    Q2, K2, V2 → Output 2    Qh, Kh, Vh → Output h
           │                         │                         │
           └─────────────────────────┼─────────────────────────┘
                                     ▼
                      CONCATENATE [Output 1, Output 2, ... Output h]
                                     ▼
                     Linear Output Projection Matrix (W_O)
                                     ▼
                      Final MHA Output Tensor [seq_len, d_model]
```

### Causal Masking (Lower Triangular Matrix)

```
Target Sentence: "I love learning AI"

Raw Attention Scores:              Causal Mask (1=Keep, 0=Mask):
     I   love learning AI              I   love learning AI
I   [ 2.1  0.4   1.2   0.9 ]      I   [ 1    0      0      0  ]
love[ 1.5  3.2   0.8   1.1 ]  x   love[ 1    1      0      0  ]
learn[ 0.8  1.9   2.5   1.4 ]      learn[ 1    1      1      0  ]
AI  [ 1.1  0.7   1.8   3.0 ]      AI  [ 1    1      1      1  ]

Fill 0 positions with -inf before Softmax →
Future token probabilities become EXACTLY 0.0000!
```

---

## 5. Deep Concept Explanation

### Multi-Head Math Breakdown
Given number of heads $h$ and embedding dimension $d_{model}$:
$$\text{Head dimension } d_k = \frac{d_{model}}{h}$$

For each head $i \in [1, h]$:
$$\text{head}_i = \text{Attention}\left(X W_i^Q, X W_i^K, X W_i^V\right)$$

Where $W_i^Q \in \mathbb{R}^{d_{model} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{model} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{model} \times d_k}$.

Finally, concatenate all head outputs and project with $W^O \in \mathbb{R}^{d_{model} \times d_{model}}$:
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

### Why Masked Attention is Mandatory for Generative LLMs
In Encoder models (like BERT), every token can see every other token (bidirectional).
In Decoder models (like GPT-4), when predicting word 4 ("learning"), the model MUST NOT see word 4 or word 5. 

To enforce this, we set upper-triangular positions in the score matrix to $-\infty$:
$$e^{-\infty} = 0.0$$
This guarantees that Softmax assigns **zero probability weight** to any future token position!

---

## 6. Practical Examples

1. **Example 1 (Head Dimension Splitting)**:
   - $d_{model} = 768$, $h = 12 \rightarrow d_k = 768 / 12 = 64$ dimensions per head.
2. **Example 2 (Causal Mask Matrix Shape)**:
   - Sequence length $N = 4 \rightarrow$ Mask matrix is a $4 \times 4$ lower triangular matrix of 1s and 0s.
3. **Example 3 (Multi-Head vs Single-Head Capacity)**:
   - 8 parallel 64D heads have the exact same computational cost as 1 single 512D head, but offer 8 distinct representational subspaces!
4. **Example 4 (BERT vs GPT Masking)**:
   - BERT: Unmasked bidirectional attention.
   - GPT: Causal masked autoregressive attention.
5. **Example 5 (-inf Softmax Property)**:
   - $\text{Softmax}([3.2, 1.5, -\infty, -\infty]) = [0.844, 0.156, 0.000, 0.000]$.

---

## 7. Python Demonstration

Run this code in [code/day6_multihead_masked_attention.py](file:///Users/sanketbisne/my-ai-course/code/day6_multihead_masked_attention.py):

```python
import torch
import torch.nn.functional as F

seq_len = 4
scores = torch.randn(seq_len, seq_len)

# Create Causal Mask (Lower Triangular)
causal_mask = torch.tril(torch.ones(seq_len, seq_len))

# Mask future positions with -inf
masked_scores = scores.masked_fill(causal_mask == 0, float('-inf'))
attn_weights = F.softmax(masked_scores, dim=-1)

print("Causal Mask Matrix:\n", causal_mask.numpy())
print("Causal Attention Weights (Softmax output):\n", attn_weights.numpy().round(3))
```

**Expected Output**:
```
Causal Mask Matrix:
[[1. 0. 0. 0.]
 [1. 1. 0. 0.]
 [1. 1. 1. 0.]
 [1. 1. 1. 1.]]

Causal Attention Weights (Softmax output):
[[1.    0.    0.    0.   ]
 [0.612 0.388 0.    0.   ]
 [0.189 0.245 0.566 0.   ]
 [0.104 0.221 0.315 0.360]]
```

---

## 8. Mini Project: PyTorch Multi-Head Attention
Run [code/day6_multihead_masked_attention.py](file:///Users/sanketbisne/my-ai-course/code/day6_multihead_masked_attention.py) to instantiate a `MultiHeadAttention` class with 2 heads and verify causal masking output shapes!

---

## 9. Practice Questions

1. **Multiple-Choice**: In Multi-Head Attention with $d_{model} = 512$ and $h = 8$ heads, what is the dimension $d_k$ of each individual head?
   - A) 512
   - B) 256
   - C) 64
   - D) 8
2. **True/False**: Causal masking fills forbidden future position scores with `0.0` *before* taking the Softmax.
3. **Short-Answer**: Why do we fill masked positions with $-\infty$ instead of $0.0$ before Softmax?
4. **Conceptual**: What is the purpose of the final linear projection matrix $W^O$ at the end of Multi-Head Attention?

---

## 10. Answers
1. **C** - $d_k = d_{model} / h = 512 / 8 = 64$.
2. **False** - Masked positions are filled with $-\infty$ before Softmax so that $\text{Softmax}(-\infty)$ equals $0.0$ attention weight. (Filling with $0.0$ before Softmax would result in $e^0 = 1.0$, giving future tokens non-zero weight!).
3. **Answer**: $e^{-\infty} = 0$, which forces Softmax to assign zero probability weight to future positions.
4. **Answer**: $W^O$ combines and projects the concatenated outputs of all independent attention heads back into a unified $d_{model}$ vector space.

---

## 11. Interview Questions

### Beginner
- **Q**: What is the main motivation behind Multi-Head Attention compared to Single-Head Attention?
- **A**: Multi-Head Attention enables the model to attend to information from different representation subspaces at different sequence positions simultaneously, capturing diverse syntactic and semantic relationships.

### Intermediate
- **Q**: Explain how causal masking enables autoregressive generation in decoder models like GPT.
- **A**: Causal masking applies a lower-triangular mask of $-\infty$ to the attention logits prior to Softmax, preventing token $t$ from attending to any token $t+k$ where $k > 0$. This ensures training loss can be computed in parallel across the sequence without target data leakage.

---

## 12. Common Mistakes
- **Mistake 1**: Thinking Multi-Head Attention increases total computational cost proportionally to head count. (Because vector dimensions are split $d_k = d_{model} / h$, total compute remains nearly identical!).
- **Mistake 2**: Applying causal masking during BERT encoder pre-training (BERT relies on bidirectional unmasked context).

---

## 13. Cheat Sheet
- **Multi-Head Attention**: Parallel representation subspaces ($d_k = d_{model} / h$).
- **Concat & Project**: $\text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$.
- **Causal Mask**: Lower triangular matrix of 1s (allowed) and 0s (masked).
- **Mask Fill Value**: $-\infty$ before Softmax $\rightarrow 0.0$ probability output.

---

## 14. Revision: What Should I Remember?
- *"Multi-head attention gives the AI multiple pairs of eyes, while causal masking stops it from peeking at future answers!"*
