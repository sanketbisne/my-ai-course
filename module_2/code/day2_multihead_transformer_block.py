"""
Module 2 - Day 2: Complete Mini Transformer Block from Scratch
--------------------------------------------------------------
This script demonstrates:
1. Multi-Head Attention (Parallel subspace splitting).
2. Residual Connections (Add & Norm).
3. Layer Normalization (nn.LayerNorm).
4. Feed-Forward Network (FFN).
5. Mini Project: Assembling a complete PyTorch Transformer Block.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)

# ==========================================
# 1. MULTI-HEAD ATTENTION MODULE
# ==========================================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch, seq, dim = x.shape
        
        Q = self.W_q(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(batch, seq, dim)
        return self.W_o(out)

# ==========================================
# 2. FEED-FORWARD NETWORK (FFN)
# ==========================================
class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

# ==========================================
# 3. MINI TRANSFORMER BLOCK
# ==========================================
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, d_ff)

    def forward(self, x, mask=None):
        # 1. Multi-Head Self-Attention with Residual Add & Norm
        attn_out = self.mha(x, mask=mask)
        x = self.norm1(x + attn_out) # Residual 1
        
        # 2. Feed-Forward Network with Residual Add & Norm
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)  # Residual 2
        return x

print("="*65)
print("[1] MINI TRANSFORMER BLOCK DEMONSTRATION")
print("="*65)

batch_size = 2
seq_len = 4
d_model = 16
num_heads = 2
d_ff = 64

# Dummy input token tensor
input_tensor = torch.randn(batch_size, seq_len, d_model)
block = TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff)

output_tensor = block(input_tensor)

print(f"Input Tensor Shape:  {input_tensor.shape}")
print(f"Output Tensor Shape: {output_tensor.shape}")
print("\nSample Output Vector (Batch 0, Token 0):\n", output_tensor[0, 0].detach().numpy().round(3))
print("SUCCESS: Complete Transformer Block constructed and validated!")
