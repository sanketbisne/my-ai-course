"""
Day 5: The Attention Mechanism & Scaled Dot-Product Self-Attention
------------------------------------------------------------------
This script demonstrates:
1. Query (Q), Key (K), Value (V) projections.
2. Computing Attention Scores, Scaling by sqrt(d_k), and Softmax normalizations.
3. Weighted sum of Values.
4. Mini Project: Single-Head Self-Attention Layer from Scratch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)

print("="*60)
print("[1] STEP-BY-STEP SELF-ATTENTION CALCULATION")
print("="*60)

# Input sequence length: 3 tokens ("The", "cat", "sat")
# Vector dimension: d_model = 4
seq_len = 3
d_model = 4
d_k = 4 # Key/Query dimension

# Dummy input token embeddings (X)
X = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],  # "The"
    [0.0, 2.0, 0.0, 1.0],  # "cat"
    [1.0, 1.0, 0.0, 0.0]   # "sat"
], dtype=torch.float32)

print("Input Embeddings Matrix X (shape [3, 4]):\n", X.numpy())

# Linear projection weight matrices W_Q, W_K, W_V
W_Q = torch.randn(d_model, d_k)
W_K = torch.randn(d_model, d_k)
W_V = torch.randn(d_model, d_k)

# Step 1: Compute Q, K, V
Q = torch.matmul(X, W_Q)
K = torch.matmul(X, W_K)
V = torch.matmul(X, W_V)

print("\nComputed Query Matrix Q:\n", Q.detach().numpy().round(3))
print("\nComputed Key Matrix K:\n", K.detach().numpy().round(3))
print("\nComputed Value Matrix V:\n", V.detach().numpy().round(3))

# Step 2: Calculate Raw Attention Scores (Q * K^T)
raw_scores = torch.matmul(Q, K.T)
print("\nRaw Attention Scores (Q * K^T):\n", raw_scores.detach().numpy().round(3))

# Step 3: Scale by sqrt(d_k) to prevent exploding gradients
scaled_scores = raw_scores / math.sqrt(d_k)
print("\nScaled Attention Scores (scores / sqrt(d_k)):\n", scaled_scores.detach().numpy().round(3))

# Step 4: Softmax to convert scores into attention weights (probabilities summing to 1)
attention_weights = F.softmax(scaled_scores, dim=-1)
print("\nAttention Weights Matrix (Softmax probabilities):\n", attention_weights.detach().numpy().round(4))

# Step 5: Weighted sum of Value vectors
output = torch.matmul(attention_weights, V)
print("\nFinal Self-Attention Contextual Output Vectors (Attention_Weights * V):\n", output.detach().numpy().round(3))

# ==========================================
# 2. MINI PROJECT: PYTORCH SELF-ATTENTION MODULE
# ==========================================
class SingleHeadSelfAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()
        self.d_k = d_k
        self.w_q = nn.Linear(d_model, d_k, bias=False)
        self.w_k = nn.Linear(d_model, d_k, bias=False)
        self.w_v = nn.Linear(d_model, d_k, bias=False)

    def forward(self, x):
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

print("\n" + "="*60)
print("[2] MINI PROJECT: PyTorch Self-Attention Layer Output")
print("="*60)
layer = SingleHeadSelfAttention(d_model=4, d_k=4)
out_vecs, weights = layer(X)
print("Output Context Vectors Shape:", out_vecs.shape)
print("Attention Weights Matrix shape:", weights.shape)
print("Attention Weights Sample:\n", weights.detach().numpy().round(4))
