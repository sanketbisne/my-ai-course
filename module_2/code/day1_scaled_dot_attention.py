"""
Module 2 - Day 1: Scaled Dot-Product Attention from Scratch
------------------------------------------------------------
This script demonstrates:
1. Pure PyTorch Tensor operations for Query (Q), Key (K), Value (V).
2. Matrix multiplication (Q * K^T) and scaling by 1 / sqrt(d_k).
3. Softmax activation to convert raw scores into attention probabilities.
4. Weighted aggregation of Value vectors.
5. Mini Project: ScaledDotProductAttention PyTorch class with shape checks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)

print("="*65)
print("[1] ATTENTION FROM SCRATCH: SINGLE & MULTIPLE TOKENS")
print("="*65)

# Setup dimensions
batch_size = 1
seq_len = 3      # 3 tokens: ["Learning", "AI", "is"]
d_model = 4      # Input vector dimension per token
d_k = 4          # Key/Query vector dimension
d_v = 4          # Value vector dimension

# Random input token matrix X [batch_size, seq_len, d_model]
X = torch.randn(batch_size, seq_len, d_model)
print(f"Input Matrix X Shape: {X.shape}")

# Projection weight matrices
W_q = torch.randn(d_model, d_k)
W_k = torch.randn(d_model, d_k)
W_v = torch.randn(d_model, d_v)

# Step 1: Compute Q, K, V
Q = torch.matmul(X, W_q)  # Shape [1, 3, 4]
K = torch.matmul(X, W_k)  # Shape [1, 3, 4]
V = torch.matmul(X, W_v)  # Shape [1, 3, 4]

print(f"Query (Q) Shape: {Q.shape}")
print(f"Key (K) Shape:   {K.shape}")
print(f"Value (V) Shape: {V.shape}")

# Step 2: Compute raw similarity scores Q * K^T
# Transpose last two dimensions of K -> K^T shape [1, 4, 3]
scores = torch.matmul(Q, K.transpose(-2, -1))
print(f"\nRaw Attention Scores Shape [batch, seq, seq]: {scores.shape}")
print("Raw Scores Matrix:\n", scores[0].detach().numpy().round(3))

# Step 3: Scale by sqrt(d_k)
scaled_scores = scores / math.sqrt(d_k)
print("\nScaled Scores Matrix (divided by sqrt(4) = 2.0):\n", scaled_scores[0].detach().numpy().round(3))

# Step 4: Softmax across rows
attn_weights = F.softmax(scaled_scores, dim=-1)
print("\nSoftmax Attention Weights (Sum across each row = 1.0):\n", attn_weights[0].detach().numpy().round(4))
print("Row sum validation:", attn_weights[0].sum(dim=-1).detach().numpy().round(4))

# Step 5: Weighted sum of Value vectors
output = torch.matmul(attn_weights, V)
print(f"\nContextual Output Tensor Shape: {output.shape}")
print("Contextual Output Vectors:\n", output[0].detach().numpy().round(3))

# ==========================================
# MINI PROJECT: ScaledDotProductAttention Class
# ==========================================
class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.d_k = d_k

    def forward(self, Q, K, V, mask=None):
        # Q: [batch, heads, seq_len, d_k]
        # K: [batch, heads, seq_len, d_k]
        # V: [batch, heads, seq_len, d_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

print("\n" + "="*65)
print("[2] MINI PROJECT: PyTorch ScaledDotProductAttention Module Test")
print("="*65)

attn_layer = ScaledDotProductAttention(d_k=4)
context_out, weights_out = attn_layer(Q, K, V)

print("Module Output Shape: ", context_out.shape)
print("Attention Weights Shape:", weights_out.shape)
print("SUCCESS: Scaled Dot-Product Attention built from scratch!")
