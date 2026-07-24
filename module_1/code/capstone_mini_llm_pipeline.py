"""
=============================================================================
FINAL CAPSTONE PROJECT: Complete End-to-End Mini LLM Transformer Pipeline
=============================================================================
This capstone script combines all foundational concepts learned across the 7-day course:
1. Tokenization & Vocabulary Lookup (Text -> Token IDs)
2. Token Embedding Lookup (Token IDs -> Dense Vectors)
3. Sinusoidal Positional Encoding (Adding Position Signals)
4. Multi-Head Causal Self-Attention Layer (Q, K, V + Scaling + Causal Masking)
5. Feed-Forward Network & Projection Layer (Predicting Next Token Logits)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import re

torch.manual_seed(42)

print("="*75)
print("              STARTING MINI-LLM CAPSTONE PIPELINE DEMO")
print("="*75)

# ---------------------------------------------------------------------------
# STEP 1: TOKENIZER & VOCABULARY SETUP
# ---------------------------------------------------------------------------
class CapstoneTokenizer:
    def __init__(self):
        self.vocab = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
        self.inv_vocab = {0: "<PAD>", 1: "<UNK>", 2: "<BOS>", 3: "<EOS>"}
        
    def fit_on_text(self, text):
        words = re.findall(r'\w+|[^\w\s]', text.lower())
        for w in words:
            if w not in self.vocab:
                idx = len(self.vocab)
                self.vocab[w] = idx
                self.inv_vocab[idx] = w
                
    def encode(self, text):
        words = re.findall(r'\w+|[^\w\s]', text.lower())
        return [self.vocab.get(w, self.vocab["<UNK>"]) for w in words]
        
    def decode(self, ids):
        return " ".join([self.inv_vocab.get(idx, "<UNK>") for idx in ids])

training_corpus = "transformers power artificial intelligence models like chatgpt and claude step by step."
tokenizer = CapstoneTokenizer()
tokenizer.fit_on_text(training_corpus)

sample_prompt = "transformers power artificial intelligence"
token_ids = tokenizer.encode(sample_prompt)

print(f"\n[Step 1] Tokenization:")
print(f"  Input Prompt:      '{sample_prompt}'")
print(f"  Vocabulary Size:   {len(tokenizer.vocab)}")
print(f"  Token IDs:         {token_ids}")

# ---------------------------------------------------------------------------
# STEP 2 & 3: TOKEN EMBEDDINGS & POSITIONAL ENCODING
# ---------------------------------------------------------------------------
vocab_size = len(tokenizer.vocab)
d_model = 16  # Vector dimension
seq_len = len(token_ids)

embedding_layer = nn.Embedding(vocab_size, d_model)

# Sinusoidal Positional Encoding
pe = torch.zeros(seq_len, d_model)
position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
pe[:, 0::2] = torch.sin(position * div_term)
pe[:, 1::2] = torch.cos(position * div_term)

input_tensor = torch.tensor([token_ids]) # Shape [1, seq_len]
token_vectors = embedding_layer(input_tensor) # Shape [1, seq_len, d_model]
x_pos = token_vectors + pe.unsqueeze(0) # Combined Token + Positional Vectors

print(f"\n[Steps 2 & 3] Embeddings + Positional Encodings:")
print(f"  Token Vector Matrix Shape:         {token_vectors.shape}")
print(f"  Combined Representation Shape:    {x_pos.shape}")

# ---------------------------------------------------------------------------
# STEP 4: CAUSAL MULTI-HEAD ATTENTION
# ---------------------------------------------------------------------------
class CausalMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch, seq, dim = x.shape
        Q = self.w_q(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Causal mask so tokens cannot look ahead
        mask = torch.tril(torch.ones(seq, seq)).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, V)
        out = out.transpose(1, 2).contiguous().view(batch, seq, dim)
        return self.w_o(out), weights

attn_layer = CausalMultiHeadAttention(d_model=16, num_heads=2)
attn_output, attn_weights = attn_layer(x_pos)

print(f"\n[Step 4] Causal Multi-Head Attention:")
print(f"  Attention Output Tensor Shape:     {attn_output.shape}")
print(f"  Attention Weight Matrix Shape:     {attn_weights.shape}")

# ---------------------------------------------------------------------------
# STEP 5: PROJECTION HEAD & NEXT-TOKEN PREDICTION
# ---------------------------------------------------------------------------
lm_head = nn.Linear(d_model, vocab_size)
logits = lm_head(attn_output) # Shape [1, seq_len, vocab_size]
next_token_logits = logits[0, -1, :] # Logits for the final sequence position
probs = F.softmax(next_token_logits, dim=-1)

top_predicted_id = torch.argmax(probs).item()
predicted_word = tokenizer.inv_vocab.get(top_predicted_id, "<UNK>")

print(f"\n[Step 5] Next-Token Output Head:")
print(f"  Logits Shape (all positions):     {logits.shape}")
print(f"  Predicted Next Token ID:          {top_predicted_id}")
print(f"  Predicted Next Word:              '{predicted_word}'")
print(f"  Top Token Probability:            {probs[top_predicted_id].item():.4f}")

print("\n" + "="*75)
print("          CAPSTONE PIPELINE EXECUTED SUCCESSFULLY!")
print("===========================================================================")
