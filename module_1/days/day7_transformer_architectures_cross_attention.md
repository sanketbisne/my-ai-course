# Day 7: The Complete Transformer Ecosystem — Encoder, Decoder & Cross-Attention

---

## 1. Learning Goals
By the end of Day 7, you will be able to:
- Compare the 3 primary Transformer architectural families: **Encoder-Only**, **Decoder-Only**, and **Encoder-Decoder**.
- Explain the mechanics of **Cross-Attention** (where Query $Q$ comes from the Decoder and Key/Value $K,V$ come from the Encoder).
- Identify famous real-world models in each family (BERT, GPT-4, Llama 3, T5, Whisper).
- Understand when to select each architecture for specific AI tasks (classification vs text generation vs translation).
- Inspect pretrained model layers and parameters using Hugging Face Transformers in Python.

---

## 2. Beginner-Friendly Explanation
Over the past 6 days, we built all the individual Lego bricks of the Transformer: Tokenizers, Embeddings, Positional Encodings, Self-Attention, Multi-Head Attention, and Causal Masks.

Today, we assemble these pieces into **3 complete AI Architectures**:

1. **The Encoder-Only (The Reader / Detective)**:
   - Reads the whole text at once from left to right and right to left (Bidirectional).
   - Excellent at understanding, classifying, and searching text (e.g., BERT).
2. **The Decoder-Only (The Writer / Storyteller)**:
   - Reads left-to-right only and predicts the next token one by one (Autoregressive).
   - Excellent at writing text, coding, and chatting (e.g., ChatGPT, Claude, Llama 3).
3. **The Encoder-Decoder (The Translator / Converter)**:
   - Has a Reader component (Encoder) that ingests source text, and a Writer component (Decoder) that generates output text while constantly looking back at the reader using **Cross-Attention**!
   - Excellent at translation, summarization, and audio transcription (e.g., T5, Whisper).

Immediate Jargon Definitions:
- **Cross-Attention**: An attention layer in the decoder where Query ($Q$) vectors come from the target text being generated, but Key ($K$) and Value ($V$) vectors come from the encoder's output.
- **Feed-Forward Network (FFN)**: A standard two-layer neural network applied to each token vector independently after attention.
- **Residual Connection (Add & Norm)**: Adding the input of a layer back to its output ($X + \text{SubLayer}(X)$) to prevent signals from fading in deep networks.

---

## 3. Everyday Analogies

### Analogy 1: The Three Types of Office Workers
- **Encoder-Only (Document Reviewer)**: Reads an entire 50-page legal contract, highlights key risks, and assigns a risk score. (Does not write new stories).
- **Decoder-Only (Fiction Author)**: Sits with a blank notebook and continues writing a story line by line from imagination.
- **Encoder-Decoder (Simultaneous Interpreter)**: Listens to a speaker talking in French (Encoder processes French), and simultaneously speaks out the English translation (Decoder generates English using Cross-Attention to French notes!).

---

## 4. Visual Explanation

### The Original Encoder-Decoder Architecture (Vaswani et al., 2017)

```
        INPUT TEXT                                  TARGET TEXT
            │                                            │
   [ Token Embedding ]                          [ Token Embedding ]
            │                                            │
   [ Positional Encod. ]                        [ Positional Encod. ]
            │                                            │
            ▼                                            ▼
┌───────────────────────┐                    ┌───────────────────────┐
│     ENCODER BLOCK     │                    │     DECODER BLOCK     │
│  ┌─────────────────┐  │                    │  ┌─────────────────┐  │
│  │ Multi-Head Self │  │                    │  │ Masked Causal   │  │
│  │   Attention     │  │                    │  │ Self-Attention  │  │
│  └────────┬────────┘  │                    │  └────────┬────────┘  │
│           │           │                    │           │           │
│  ┌────────┴────────┐  │  K, V vectors      │  ┌────────┴────────┐  │
│  │ Feed-Forward    ├──┼───────────────────►│  │ CROSS-ATTENTION │  │
│  │    Network      │  │ (Encoder Context)  │  │ (Q=Dec, K,V=Enc)│  │
│  └─────────────────┘  │                    │  └────────┬────────┘  │
└───────────┬───────────┘                    │  ┌────────┴────────┐  │
            │                                │  │ Feed-Forward    │  │
            ▼                                │  └─────────────────┘  │
    Encoded Feature                          └───────────┬───────────┘
    Context Matrix                                       │
                                                         ▼
                                                [ Linear & Softmax ]
                                                         │
                                                         ▼
                                               Next Token Prediction
```

---

## 5. Deep Concept Explanation

### Cross-Attention Mechanics
In Cross-Attention:
- **Query ($Q$)**: Generated from the Decoder's hidden states: $Q = X_{\text{decoder}} W_Q$.
- **Key ($K$)**: Generated from the Encoder's final outputs: $K = H_{\text{encoder}} W_K$.
- **Value ($V$)**: Generated from the Encoder's final outputs: $V = H_{\text{encoder}} W_V$.

This allows every target word being generated in the Decoder to attend directly across all source words in the Encoder!

### Architecture Taxonomy Comparison Table

| Architecture | Attention Masking | Attention Types | Primary Superpower | Real-World Models |
| :--- | :--- | :--- | :--- | :--- |
| **Encoder-Only** | Unmasked (Bidirectional) | Self-Attention | Classification, Embedding Extraction, Search | BERT, RoBERTa, DeBERTa |
| **Decoder-Only** | Causal Masking (Unidirectional) | Causal Self-Attention | Open-ended Generation, Reasoning, Chat | GPT-4, Llama 3, Claude 3, Mistral |
| **Encoder-Decoder** | Encoder: Unmasked<br>Decoder: Causal | Self-Attention + Cross-Attention | Sequence-to-Sequence (Translation, Audio-to-Text) | T5, BART, Whisper |

---

## 6. Practical Examples

1. **Example 1 (BERT Classification Task)**:
   - Input: `"This movie was fantastic!"` $\rightarrow$ BERT Encoder processes full sentence $\rightarrow$ Output label: `POSITIVE` (99.2%).
2. **Example 2 (GPT Autoregressive Generation)**:
   - Input: `"Once upon a"` $\rightarrow$ GPT Decoder predicts `"time"` $\rightarrow$ Input becomes `"Once upon a time"`, predicts `"there"`.
3. **Example 3 (T5 Machine Translation)**:
   - Input to Encoder: `"translate English to German: The cat sleeps."`
   - Decoder outputs: `"Die Katze schläft."`
4. **Example 4 (Whisper Speech-to-Text)**:
   - Audio spectrogram features fed into Encoder $\rightarrow$ Decoder generates text transcript using Cross-Attention.
5. **Example 5 (Cross-Attention Shape Verification)**:
   - Source seq len = 10, Target seq len = 4. Cross-attention weight matrix shape = $[4, 10]$.

---

## 7. Python Demonstration

Run this code in [code/day7_transformer_architectures.py](file:///Users/sanketbisne/my-ai-course/code/day7_transformer_architectures.py):

```python
import torch

# Cross-Attention functional demonstration
seq_enc, seq_dec, d_model = 5, 3, 4

encoder_output = torch.randn(seq_enc, d_model) # [5, 4]
decoder_state = torch.randn(seq_dec, d_model)  # [3, 4]

# Q from decoder, K & V from encoder
Q = decoder_state
K = encoder_output
V = encoder_output

cross_scores = torch.matmul(Q, K.T) / (d_model ** 0.5) # [3, 5]
cross_weights = torch.softmax(cross_scores, dim=-1)
cross_context = torch.matmul(cross_weights, V)

print("Cross-Attention Weight Matrix Shape [Dec x Enc]:", cross_weights.shape)
print("Cross-Attention Weights:\n", cross_weights.numpy().round(3))
```

**Expected Output**:
```
Cross-Attention Weight Matrix Shape [Dec x Enc]: torch.Size([3, 5])
Cross-Attention Weights:
[[0.182 0.301 0.114 0.219 0.184]
 [0.241 0.155 0.288 0.198 0.118]
 [0.109 0.412 0.151 0.192 0.136]]
```

---

## 8. Mini Project: Architecture Inspector
Run [code/day7_transformer_architectures.py](file:///Users/sanketbisne/my-ai-course/code/day7_transformer_architectures.py) to inspect layer counts, hidden dimensions, and total parameter counts across BERT, GPT-2, and T5!

---

## 9. Practice Questions

1. **Multiple-Choice**: Where do Key ($K$) and Value ($V$) vectors originate in a Cross-Attention layer?
   - A) From the Decoder's input
   - B) From the Encoder's output
   - C) From a random normal distribution
   - D) From the linear output head
2. **True/False**: Decoder-only models (like GPT-4) use bidirectional unmasked attention so tokens can look at the future.
3. **Short-Answer**: Which architecture family is best suited for building a document search embedding model?
4. **Conceptual**: Why have Decoder-only architectures become dominant for modern general-purpose Large Language Models?

---

## 10. Answers
1. **B** - In Cross-Attention, Keys and Values come from the **Encoder's output**, while Queries come from the **Decoder's target state**.
2. **False** - Decoder-only models use **Causal Masking** (unidirectional attention) so tokens cannot see future positions.
3. **Answer**: **Encoder-Only** (e.g., BERT, BGE, E5) because bidirectional attention captures rich semantic representations of full documents.
4. **Answer**: Decoder-only models unify all tasks (QA, reasoning, coding, translation, summarization) into a single next-token prediction objective, scaling efficiently with data and parameters!

---

## 11. Interview Questions

### Beginner
- **Q**: Differentiate between Encoder-Only, Decoder-Only, and Encoder-Decoder architectures.
- **A**: Encoder-Only models process full bidirectional context for understanding tasks. Decoder-Only models generate text autoregressively using causal masking. Encoder-Decoder models use both components connected via cross-attention for sequence transduction (translation).

### Intermediate
- **Q**: What is the purpose of Residual Connections ($X + \text{SubLayer}(X)$) and Layer Normalization in Transformer blocks?
- **A**: Residual connections prevent vanishing gradients in deep networks by providing a direct identity path for gradients during backpropagation. Layer Normalization stabilizes hidden state dynamics across layers.

---

## 12. Common Mistakes
- **Mistake 1**: Thinking GPT models contain an Encoder. (GPT models are Decoder-Only; they have no encoder or cross-attention layers!).
- **Mistake 2**: Believing Cross-Attention is used inside BERT. (BERT is Encoder-Only and uses Self-Attention exclusively).

---

## 13. Cheat Sheet
- **Encoder-Only**: Bidirectional, Self-Attention (BERT).
- **Decoder-Only**: Autoregressive, Causal Self-Attention (GPT, Llama).
- **Encoder-Decoder**: Bidirectional Encoder + Autoregressive Decoder with Cross-Attention (T5, Whisper).
- **Cross-Attention**: $Q = \text{Decoder}, K = \text{Encoder}, V = \text{Encoder}$.

---

## 14. Revision: What Should I Remember?
- *"Encoders read and understand, Decoders write and generate, and Cross-Attention connects the writer to the reader!"*
