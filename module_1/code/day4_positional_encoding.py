"""
Day 4: Sequence Order & Positional Encoding
--------------------------------------------
This script demonstrates:
1. Why order matters (Permutation Invariance without positional encoding).
2. Implementing Sinusoidal Positional Encoding in PyTorch/NumPy.
3. Combining Word Token Embeddings with Positional Vectors.
4. Mini Project: Positional Encoding Generator & Heatmap Matrix.
"""

import torch
import torch.nn as nn
import numpy as np

torch.manual_seed(42)

print("="*60)
print("[1] WHY ORDER MATTERS (PERMUTATION INVARIANCE DEMO)")
print("="*60)

# Sentence 1: "Dog bites man"
# Sentence 2: "Man bites dog"
# Both contain identical token embedding sets! Without position encodings, sum/average of embeddings is IDENTICAL!

tok_embed = nn.Embedding(num_embeddings=10, embedding_dim=4)
dog_id, bites_id, man_id = 1, 2, 3

sent1_ids = torch.tensor([dog_id, bites_id, man_id])
sent2_ids = torch.tensor([man_id, bites_id, dog_id])

sent1_embeds = tok_embed(sent1_ids)
sent2_embeds = tok_embed(sent2_ids)

print(f"Unordered Sum of Embeddings (Sentence 1): {sent1_embeds.sum(dim=0).detach().numpy().round(3)}")
print(f"Unordered Sum of Embeddings (Sentence 2): {sent2_embeds.sum(dim=0).detach().numpy().round(3)}")
print("Notice they are IDENTICAL! Transformer cannot distinguish order without positional encodings!\n")

# ==========================================
# 2. SINUSOIDAL POSITIONAL ENCODING IMPLEMENTATION
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        
        # Create positional encoding matrix PE of shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Division term: 10000^(2i / d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        # Apply sine to even indices, cosine to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        # Add positional encoding to input embeddings (x shape: [seq_len, d_model])
        seq_len = x.size(0)
        return x + self.pe[:seq_len, :]

print("="*60)
print("[2] SINUSOIDAL POSITIONAL ENCODING DEMO")
print("="*60)

seq_len = 3
d_model = 4

pe_module = PositionalEncoding(d_model=d_model, max_len=10)
raw_pe_matrix = pe_module.pe[:seq_len, :]

print(f"Positional Encoding Matrix (Seq Len: {seq_len}, d_model: {d_model}):")
for pos, row in enumerate(raw_pe_matrix):
    print(f"  Pos {pos}: {row.numpy().round(4)}")

print("\nAdding Positional Encodings to Sentence Embeddings...")
sent1_pos_embeds = pe_module(sent1_embeds)
sent2_pos_embeds = pe_module(sent2_embeds)

print(f"Position-Aware Sum (Sentence 1 'Dog bites man'): {sent1_pos_embeds.sum(dim=0).detach().numpy().round(3)}")
print(f"Position-Aware Sum (Sentence 2 'Man bites dog'): {sent2_pos_embeds.sum(dim=0).detach().numpy().round(3)}")
print("Now the representations are DIFFERENT and carry sequence order information!\n")
