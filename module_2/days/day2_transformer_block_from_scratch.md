# Day 2: Building a Complete Mini Transformer Block from Scratch

---

## 1. Learning Goals
By the end of Day 2, you will be able to:
- Explain why a single attention head is expanded into **Multi-Head Attention**.
- Understand the role of **Residual Connections ($X + \text{SubLayer}(X)$)** in preventing vanishing gradients.
- Contrast **Layer Normalization** with Batch Normalization.
- Explain the role of the **Feed-Forward Network (FFN)** in adding non-linear capacity.
- Assemble a complete, functional PyTorch Transformer Block from scratch.

---

## 2. Beginner-Friendly Explanation
Yesterday, we built a single attention head. Today, we assemble all the components around attention to build a complete **Transformer Block**—the core repeating engine block of BERT, GPT, and T5!

Think of a Transformer Block like a high-tech factory assembly line:
1. **Multi-Head Attention**: Multiple teams of workers look at different aspects of the incoming sentence in parallel.
2. **Residual Connection ("Highway Pass")**: A backup safety highway that carries the original unchanged input straight to the end so nothing gets lost or corrupted.
3. **Layer Normalization**: A stabilizer that rescales numbers so they don't explode or shrink to zero.
4. **Feed-Forward Network**: An individual processing workshop where each word gets processed independently to refine its features.

Technical Terms Defined:
- **Residual Connection**: Adding the original input vector back to the output vector ($X + f(X)$).
- **Layer Normalization (LayerNorm)**: Calculating mean and variance across vector features for each token independently.
- **Feed-Forward Network (FFN)**: A two-layer linear network with a ReLU/GELU activation function applied to each token vector.

---

## 3. Everyday Analogies
- **Residual Connection = Proofreading Markups**: Instead of rewriting a whole document from scratch, you keep the original page ($X$) and overlay your small red-ink edits ($f(X)$). If the edits are bad, the original text is still intact!
- **LayerNorm = Sound Equalizer**: Adjusting treble and bass knobs so no single instrument overwhelms the rest of the song.

---

## 4. Visual Explanation

```
Input Tensor X [batch_size, seq_len, d_model]
      │
      ├────────────────────────┐ (Residual Highway 1)
      ▼                        │
[ Multi-Head Attention ]       │
      │                        │
      ▼                        │
[ ADD & LAYER NORM ] ◄─────────┘
      │
      ├────────────────────────┐ (Residual Highway 2)
      ▼                        │
[ Feed-Forward Network ]       │
      │                        │
      ▼                        │
[ ADD & LAYER NORM ] ◄─────────┘
      │
      ▼
Output Tensor X [batch_size, seq_len, d_model]
```

---

## 5. Deep Technical Explanation

### Internal Mechanics & Math
For input $X \in \mathbb{R}^{B \times N \times D}$:

1. **Multi-Head Self-Attention Sublayer**:
   $$\tilde{X} = \text{LayerNorm}(X + \text{MultiHeadAttention}(X))$$
2. **Feed-Forward Network Sublayer**:
   $$\text{FFN}(x) = \max(0, x W_1 + b_1) W_2 + b_2$$
   $$\text{Output} = \text{LayerNorm}(\tilde{X} + \text{FFN}(\tilde{X}))$$

### Why Researchers Designed It This Way
- **Residuals ($X + f(X)$)**: During backpropagation, $\frac{\partial (X + f(X))}{\partial X} = 1 + \frac{\partial f(X)}{\partial X}$. The constant $+1$ term guarantees an unhindered gradient highway back to early layers, enabling networks with 100+ blocks to train stably!
- **LayerNorm vs BatchNorm**: Batch Normalization computes statistics across batch dimension, failing when sequence lengths vary or batch sizes are small. LayerNorm computes statistics across vector dimension $D$ for each token independently, making it batch-size invariant!

---

## 6. Coding Walkthrough

Run this code in [code/day2_multihead_transformer_block.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day2_multihead_transformer_block.py):

```python
import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x, mask=None):
        x = self.norm1(x + self.mha(x, mask=mask)) # Residual 1
        x = self.norm2(x + self.ffn(x))            # Residual 2
        return x
```

**Expected Output**:
```
Input Tensor Shape:  torch.Size([2, 4, 16])
Output Tensor Shape: torch.Size([2, 4, 16])
SUCCESS: Complete Transformer Block constructed and validated!
```

---

## 7. Attention & Transformer Block Coding
See full standalone script in [code/day2_multihead_transformer_block.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day2_multihead_transformer_block.py).

---

## 8. Fine-Tuning Walkthroughs
Model building fundamentals prepare us for Hugging Face fine-tuning starting tomorrow (Day 3).

---

## 9. Hands-on Project: Day 2
**Goal**: Assemble a `TransformerBlock` PyTorch module with MHA, LayerNorm, and FFN, verifying zero shape distortion between input and output tensors.
- Execute [code/day2_multihead_transformer_block.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day2_multihead_transformer_block.py).

---

## 10. Practice Questions

1. **MCQ**: What is the gradient derivative of a residual connection $Y = X + f(X)$ with respect to $X$?
   - A) $0$
   - B) $1 + f'(X)$
   - C) $f'(X)$
   - D) $X \cdot f'(X)$
2. **True/False**: Layer Normalization computes mean and variance across the batch dimension.
3. **Coding Exercise**: Write a 1-line PyTorch module initialization for Layer Normalization on vector dimension 768.
4. **Short Answer**: Why does the Feed-Forward Network typically expand vector dimension from $d_{model}$ to $4 \times d_{model}$ before projecting back?
5. **Scenario**: A 50-layer Transformer fails to train without residual connections. Why?

---

## 11. Answers
1. **B** - $\frac{d}{dX}(X + f(X)) = 1 + f'(X)$, providing a constant gradient flow.
2. **False** - Layer Normalization computes statistics across feature vector dimensions for each token independently (Batch Normalization computes across batch dimension).
3. **Answer**: `norm = nn.LayerNorm(768)`.
4. **Answer**: Expanding to $4 \times d_{model}$ (e.g., $768 \rightarrow 3072 \rightarrow 768$) projects features into a higher-dimensional space where non-linear activations (ReLU/GELU) can disentangle complex semantic concepts.
5. **Answer**: Deep networks without residual connections suffer from vanishing gradients, where error signals decay exponentially toward 0 as backpropagation traverses 50 layers.

---

## 12. Interview Questions

### Beginner
- **Q**: Why are residual connections important in deep Transformer architectures?
- **A**: Residual connections ($X + f(X)$) allow gradients to flow unimpeded directly back through the network during backpropagation, enabling deep model convergence without vanishing gradients.

### Intermediate
- **Q**: Compare Pre-LayerNorm vs Post-LayerNorm in Transformer blocks.
- **A**: Post-LayerNorm applies LayerNorm *after* the residual addition ($LayerNorm(X + f(X))$), requiring warm-up learning rates. Pre-LayerNorm applies LayerNorm *before* sublayers ($X + f(LayerNorm(X))$), offering superior gradient stability for deep LLMs.

---

## 13. Common Mistakes
- **Mistake 1**: Forgetting residual additions (`x = norm(ffn(x))` instead of `x = norm(x + ffn(x))`), causing severe gradient loss.
- **Mistake 2**: Mismatched inner dimensions in FFN linear layers.

---

## 14. Cheat Sheet
- **Transformer Block**: MHA + Residual Add & Norm + FFN + Residual Add & Norm.
- **Residual**: $X + f(X)$ (Gradient highway).
- **LayerNorm**: Feature-level normalization per token vector.

---

## 15. Revision: What Should I Remember Today?
- *"A Transformer Block layers multi-head attention and feed-forward networks inside residual highways and layer normalization!"*
