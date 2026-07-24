# Day 5: Focus & Context — The Attention Mechanism & Self-Attention

---

## 1. Learning Goals
By the end of Day 5, you will be able to:
- Explain why standard word embeddings need dynamic **contextualization** (e.g., "bank" of a river vs financial "bank").
- Understand the core intuition of the **Attention Mechanism**.
- Define **Query ($Q$)**, **Key ($K$)**, and **Value ($V$)** vectors using real-world analogies.
- Derive and execute the mathematical formula for **Scaled Dot-Product Self-Attention**.
- Build a functional PyTorch Self-Attention layer from scratch.

---

## 2. Beginner-Friendly Explanation
Consider the word **"bank"** in these two sentences:
1. *"I sat on the river **bank** to watch the fish."*
2. *"I walked to the **bank** to withdraw cash."*

In static word embeddings (Day 3), the word "bank" gets the **exact same vector** in both sentences! That's a problem because the meanings are completely different.

**Self-Attention** is the revolutionary breakthrough that fixes this! 
Self-Attention allows a word to look at all other words in the sentence, decide which words are relevant to it, and pull context from them to update its own vector!

In sentence 1, "bank" pays high attention to "river" and "fish", so its final representation shifts toward *nature/water*.
In sentence 2, "bank" pays high attention to "withdraw" and "cash", so its vector shifts toward *money/finance*!

Immediate Jargon Definitions:
- **Query ($Q$)**: The question vector sent out by a word asking, *"What kind of context am I looking for?"*
- **Key ($K$)**: The label vector advertised by every word answering, *"What information do I contain?"*
- **Value ($V$)**: The actual contextual content vector that gets passed along if a Query and Key match!
- **Attention Weight**: A probability score between 0.0 and 1.0 indicating how much focus word $A$ should place on word $B$.

---

## 3. Everyday Analogies

### Analogy 1: Search Engine Query, Result Key, & Web Page Content
Think of YouTube or Google Search:
- **Query ($Q$)**: What you type into the search bar (e.g., *"Python tutorial"*).
- **Key ($K$)**: The title and tags of every video on YouTube (e.g., *"Python for Beginners"*, *"Cooking Pasta"*).
- **Dot Product ($Q \cdot K$)**: How well your search query matches each video title.
- **Value ($V$)**: The actual video content you watch! Your final knowledge is a weighted combination of the most relevant videos!

### Analogy 2: Highlighting Text while Reading
When reading a textbook, your eyes naturally highlight relevant words to understand a complex pronoun:
- Sentence: *"The animal didn't cross the street because **it** was too tired."*
- When your brain processes **"it"**, your eyes jump back to **"animal"** (high attention score)!

---

## 4. Visual Explanation

```
Input Tokens:      "The"       "cat"       "sat"
                     │           │           │
Linear Projections: ┌┴┐         ┌┴┐         ┌┴┐
                    │Q│         │K│         │V│
                    └┬┘         └┬┘         └┬┘
                     └───────────┼───────────┘
                                 ▼
                     Dot-Product Similarity (Q × K^T)
                                 ▼
                     Scale by 1 / √(d_k)
                                 ▼
                     Softmax (Probabilities sum to 1.0)
                                 ▼
                     Weighted Sum (Attention Weights × V)
                                 ▼
Contextual Output:  "The"       "cat"       "sat" (Updated with full context!)
```

---

## 5. Deep Concept Explanation

### The Mathematical Formula
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

#### Step-by-Step Matrix Operations:
1. **Projection**:
   $$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$
   Where $X$ has shape $[N, d_{model}]$ and weight matrices $W_Q, W_K, W_V$ have shape $[d_{model}, d_k]$.
2. **Similarity Matrix ($Q K^T$)**:
   Multiply Query matrix by transposed Key matrix $\rightarrow$ Shape $[N, N]$. Each element $(i, j)$ contains the raw similarity score between token $i$ and token $j$.
3. **Scaling ($\frac{1}{\sqrt{d_k}}$)**:
   Divide scores by $\sqrt{d_k}$ (where $d_k$ is the Key vector dimension).
   - **Why?** For large values of $d_k$, dot products grow large in magnitude, pushing the Softmax function into regions with extremely small gradients (vanishing gradients). Scaling prevents this!
4. **Softmax Normalization**:
   Apply Softmax across rows so attention weights for each token sum up to 1.0.
5. **Weighted Value Aggregation**:
   Multiply Attention Weights $[N, N]$ by Value matrix $V$ $[N, d_v]$ to produce the final contextualized outputs $[N, d_v]$.

---

## 6. Practical Examples

1. **Example 1 (Pronoun Resolution)**:
   - *"The robot picked up the box because **it** was heavy."* $\rightarrow$ `"it"` pays 85% attention to `"box"`.
2. **Example 2 (Polysemy Disambiguation)**:
   - *"Apple released a new phone."* $\rightarrow$ `"Apple"` pays high attention to `"phone"`, shifting vector away from fruit.
3. **Example 3 (Self-Attention to Self)**:
   - Every word usually pays significant attention to *itself* (e.g., 40% to self, 60% distributed to context words).
4. **Example 4 (Scaling Factor Impact)**:
   - If $d_k = 64$, scale factor $\sqrt{d_k} = 8$. Raw score of 32 becomes $32 / 8 = 4.0$, keeping Softmax gradients stable!
5. **Example 5 (Matrix Shape Tracking)**:
   - Input $X$: $[1, 5, 512]$. $Q, K, V$: $[1, 5, 64]$. Scores $Q K^T$: $[1, 5, 5]$. Output: $[1, 5, 64]$.

---

## 7. Python Demonstration

Run this code in [code/day5_attention_mechanisms.py](file:///Users/sanketbisne/my-ai-course/code/day5_attention_mechanisms.py):

```python
import torch
import torch.nn.functional as F
import math

# Step-by-step scaled dot-product attention
def scaled_dot_product_attention(Q, K, V):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output, attn_weights

# Dummy 2-token sequence with vector dim 4
Q = K = V = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 1.0]])
out, weights = scaled_dot_product_attention(Q, K, V)

print("Attention Weights Matrix:\n", weights.numpy().round(3))
```

**Expected Output**:
```
Attention Weights Matrix:
[[0.731 0.269]
 [0.269 0.731]]
```

---

## 8. Mini Project: Single-Head Self-Attention
Run [code/day5_attention_mechanisms.py](file:///Users/sanketbisne/my-ai-course/code/day5_attention_mechanisms.py) to execute pure NumPy and PyTorch implementations of Query, Key, Value attention scaling!

---

## 9. Practice Questions

1. **Multiple-Choice**: In the formula $\text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$, why do we divide by $\sqrt{d_k}$?
   - A) To make the matrix square
   - B) To prevent vanishing gradients caused by large dot-product magnitudes
   - C) To reverse word order
   - D) To reduce vocabulary size
2. **True/False**: In self-attention, Query ($Q$), Key ($K$), and Value ($V$) are all derived from the same input sequence.
3. **Short-Answer**: What is the shape of the Attention Weights matrix for a sequence of length 10?
4. **Conceptual**: How does self-attention solve the problem of polysemy (words with multiple meanings)?

---

## 10. Answers
1. **B** - Scaling by $\sqrt{d_k}$ prevents dot products from growing excessively large, keeping Softmax gradients healthy.
2. **True** - In *Self*-Attention, $Q, K, V$ are projected from the same input embedding matrix $X$.
3. **Answer**: $[10, 10]$ (A $10 \times 10$ square matrix of attention weights).
4. **Answer**: Self-attention dynamically mixes values from surrounding context words into the target word's vector representation based on calculated relevance scores.

---

## 11. Interview Questions

### Beginner
- **Q**: What are Query, Key, and Value in self-attention?
- **A**: Query is the vector representing what a token is looking for, Key represents what a token contains/offers, and Value is the actual content vector propagated to form the updated representation.

### Intermediate
- **Q**: Why is Self-Attention preferred over RNNs for long-range dependencies?
- **A**: RNNs process tokens sequentially over $O(N)$ steps, causing information loss over long distances. Self-Attention computes direct connections between any pair of tokens in a single $O(1)$ path length step!

---

## 12. Common Mistakes
- **Mistake 1**: Forgetting to transpose the Key matrix ($K^T$) before multiplying with Query ($Q$).
- **Mistake 2**: Assuming attention weights can be negative (Softmax guarantees all weights are positive floats between $0.0$ and $1.0$).

---

## 13. Cheat Sheet
- **Formula**: $\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$
- **Query ($Q$)**: What I want.
- **Key ($K$)**: What I have.
- **Value ($V$)**: What I give.
- **Key Benefit**: Dynamic contextualization in constant path length $O(1)$!

---

## 14. Revision: What Should I Remember?
- *"Self-attention lets words talk to each other so every word gets the exact context it needs!"*
