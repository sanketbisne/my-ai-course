"""
Day 6: Multi-Head Attention & Masked (Causal) Attention
--------------------------------------------------------
This script demonstrates:
1. Causal Masking (Lower Triangular Masking for Autoregressive Decoders).
2. Multi-Head Attention projection, splitting, parallel computation, and output projection.
3. Mini Project: MultiHeadAttention PyTorch Module with Masking Support.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)

print("="*60)
print("[1] CAUSAL MASKING DEMONSTRATION")
print("="*60)

seq_len = 4
# Raw attention scores matrix (before mask)
raw_scores = torch.randn(seq_len, seq_len)

print("Raw Scores Matrix (4x4 sequence):\n", raw_scores.numpy().round(3))

# Create Causal Mask: Lower triangular matrix of 1s (0 for future tokens)
causal_mask = torch.tril(torch.ones(seq_len, seq_len))
print("\nCausal Mask Matrix (1 = allowed, 0 = masked/blocked):\n", causal_mask.numpy())

# Apply mask by filling 0 positions with -1e9 (or -inf) before softmax
masked_scores = raw_scores.masked_fill(causal_mask == 0, float('-inf'))
print("\nMasked Scores Matrix (Future tokens set to -inf):\n", masked_scores.numpy().round(2))

causal_weights = F.softmax(masked_scores, dim=-1)
print("\nCausal Attention Weights (Softmax output - notice 0.0000 probability for future tokens!):\n", causal_weights.numpy().round(4))

# ==========================================
# 2. MINI PROJECT: MULTI-HEAD ATTENTION MODULE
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
        batch_size, seq_len, d_model = x.shape
        
        # 1. Linear projection & reshape for multi-head: [batch, seq_len, num_heads, d_k] -> transpose to [batch, num_heads, seq_len, d_k]
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # 2. Scaled Dot-Product Attention per head
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        # 3. Concatenate heads back to [batch, seq_len, d_model]
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        
        # 4. Final linear projection W_O
        output = self.W_o(attn_output)
        return output, attn_weights

print("\n" + "="*60)
print("[2] MINI PROJECT: PyTorch Multi-Head Attention Class Test")
print("="*60)

mha = MultiHeadAttention(d_model=8, num_heads=2)
dummy_batch = torch.randn(1, 4, 8) # Batch size 1, Sequence length 4, Embed dim 8

# Unmasked output (Encoder mode)
out_unmasked, weights_unmasked = mha(dummy_batch)
print("Unmasked Multi-Head Output Shape:", out_unmasked.shape)

# Masked output (Decoder mode)
mask_matrix = torch.tril(torch.ones(4, 4)).unsqueeze(0).unsqueeze(0) # [1, 1, 4, 4]
out_masked, weights_masked = mha(dummy_batch, mask=mask_matrix)
print("Masked Multi-Head Output Shape:", out_masked.shape)
print("Decoder Head 0 Attention Weights:\n", weights_masked[0, 0].detach().numpy().round(3))
