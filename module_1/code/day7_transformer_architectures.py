"""
Day 7: The Complete Transformer Ecosystem (Encoder, Decoder, Cross-Attention)
-----------------------------------------------------------------------------
This script demonstrates:
1. Encoder-Only (BERT) feature extraction.
2. Decoder-Only (GPT-2) autoregressive generation.
3. Encoder-Decoder (T5 / Sequence-to-Sequence) and Cross-Attention mechanics.
4. Mini Project: Architectural comparison and parameter inspection script.
"""

import torch

print("="*60)
print("[1] CROSS-ATTENTION FUNCTIONAL DEMONSTRATION")
print("="*60)

# Cross-Attention Concept:
# Query (Q) comes from Decoder hidden state (Target sequence being generated)
# Key (K) and Value (V) come from Encoder output representations (Source context, e.g. input text to be translated)

seq_enc = 5 # Source sentence length ("The cat sat on mat")
seq_dec = 3 # Target sentence length ("Le chat assis")
d_model = 4

encoder_output_K_V = torch.randn(seq_enc, d_model)
decoder_state_Q = torch.randn(seq_dec, d_model)

# Compute Cross-Attention scores: Q_dec * K_enc^T -> shape [3, 5]
cross_scores = torch.matmul(decoder_state_Q, encoder_output_K_V.T) / (d_model ** 0.5)
cross_attn_weights = torch.softmax(cross_scores, dim=-1)
cross_context_output = torch.matmul(cross_attn_weights, encoder_output_K_V)

print(f"Encoder Sequence Length: {seq_enc}")
print(f"Decoder Sequence Length: {seq_dec}")
print(f"Cross-Attention Weights Shape [Dec_len x Enc_len]: {cross_attn_weights.shape}")
print("Cross-Attention Weight Matrix:\n", cross_attn_weights.detach().numpy().round(3))
print("Notice how each decoder token looks across all encoder tokens to gather relevant context!\n")

# ==========================================
# 2. HUGGING FACE ARCHITECTURE INSPECTION
# ==========================================
print("="*60)
print("[2] HUGGING FACE MODEL COMPARISON & INSPECTION")
print("="*60)

try:
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM
    
    print("\nLoading light model configurations...")
    
    # Encoder-Only (BERT)
    bert = AutoModel.from_pretrained("bert-base-uncased")
    bert_params = sum(p.numel() for p in bert.parameters())
    print(f"\n[Encoder-Only] BERT-base-uncased:")
    print(f"  - Layers: {len(bert.encoder.layer)}")
    print(f"  - Hidden Dim: {bert.config.hidden_size}")
    print(f"  - Attention Heads: {bert.config.num_attention_heads}")
    print(f"  - Total Parameters: {bert_params:,}")
    print(f"  - Primary Task: Text Classification, Search, Named Entity Recognition")

    # Decoder-Only (GPT-2)
    gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")
    gpt2_params = sum(p.numel() for p in gpt2.parameters())
    print(f"\n[Decoder-Only] GPT-2:")
    print(f"  - Layers: {len(gpt2.transformer.h)}")
    print(f"  - Hidden Dim: {gpt2.config.n_embd}")
    print(f"  - Attention Heads: {gpt2.config.n_head}")
    print(f"  - Total Parameters: {gpt2_params:,}")
    print(f"  - Primary Task: Text Generation, Code Generation, Chatbots")

    # Encoder-Decoder (T5)
    t5 = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    t5_params = sum(p.numel() for p in t5.parameters())
    print(f"\n[Encoder-Decoder] T5-small:")
    print(f"  - Encoder Layers: {len(t5.encoder.block)}")
    print(f"  - Decoder Layers: {len(t5.decoder.block)}")
    print(f"  - Hidden Dim: {t5.config.d_model}")
    print(f"  - Attention Heads: {t5.config.num_heads}")
    print(f"  - Total Parameters: {t5_params:,}")
    print(f"  - Primary Task: Machine Translation, Text Summarization, Q&A")

except Exception as e:
    print(f"\nNote: Pretrained model inspection skipped or offline fallback active. Error: {e}")
