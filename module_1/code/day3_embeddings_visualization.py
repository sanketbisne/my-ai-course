"""
Day 3: Continuous Embeddings & Vector Space
--------------------------------------------
This script demonstrates:
1. One-Hot Encoding vs Dense Embedding representation.
2. PyTorch nn.Embedding lookup matrix.
3. Cosine Similarity between vector embeddings.
4. Mini Project: 2D Spatial Embedding Visualization using PCA.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.decomposition import PCA

# Set seed for reproducible embedding initialization
torch.manual_seed(42)

print("="*60)
print("[1] ONE-HOT VS DENSE EMBEDDINGS")
print("="*60)

# Vocabulary: ["king", "queen", "man", "woman", "apple", "banana"]
vocab = ["king", "queen", "man", "woman", "apple", "banana"]
word2idx = {w: i for i, w in enumerate(vocab)}
vocab_size = len(vocab)
embed_dim = 4 # Small 4-dimensional continuous space

print(f"Vocabulary Size (V): {vocab_size}")
print(f"Embedding Dimension (D): {embed_dim}")

# 1. One-Hot Vectors
one_hot_king = torch.zeros(vocab_size)
one_hot_king[word2idx["king"]] = 1.0

one_hot_queen = torch.zeros(vocab_size)
one_hot_queen[word2idx["queen"]] = 1.0

print(f"\nOne-Hot 'king':  {one_hot_king.tolist()}")
print(f"One-Hot 'queen': {one_hot_queen.tolist()}")
print(f"Dot product of One-Hot vectors (No semantic relation!): {torch.dot(one_hot_king, one_hot_queen).item()}")

# 2. PyTorch Embedding Layer (Continuous Vector Matrix)
embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim)

# Extract embedding vectors
ids = torch.tensor([word2idx[w] for w in vocab])
dense_embeddings = embedding_layer(ids)

print("\nDense Vector Embeddings (Sample 4D space):")
for w, vec in zip(vocab, dense_embeddings):
    print(f"  {w:8s} -> {vec.detach().numpy().round(3)}")

# 3. Cosine Similarity Function
def cosine_similarity(v1, v2):
    return torch.dot(v1, v2) / (torch.norm(v1) * torch.norm(v2))

king_vec = dense_embeddings[word2idx["king"]]
queen_vec = dense_embeddings[word2idx["queen"]]
apple_vec = dense_embeddings[word2idx["apple"]]

sim_king_queen = cosine_similarity(king_vec, queen_vec).item()
sim_king_apple = cosine_similarity(king_vec, apple_vec).item()

print("\n[2] COSINE SIMILARITY DEMONSTRATION:")
print(f"Cosine Similarity(king, queen): {sim_king_queen:.4f}")
print(f"Cosine Similarity(king, apple): {sim_king_apple:.4f}")

# ==========================================
# 4. MINI PROJECT: PCA 2D EMBEDDING MAP
# ==========================================
print("\n" + "="*60)
print("[3] MINI PROJECT: PCA 2D EMBEDDING DIMENSION REDUCTION")
print("="*60)

pca = PCA(n_components=2)
coords_2d = pca.fit_transform(dense_embeddings.detach().numpy())

print("2D Projection Coordinates:")
for w, (x, y) in zip(vocab, coords_2d):
    print(f"  {w:8s} -> X: {x:+.4f}, Y: {y:+.4f}")

print("\n(Note: In a trained LLM, words like 'king'/'queen' cluster together, while 'apple'/'banana' form a separate cluster!)")
