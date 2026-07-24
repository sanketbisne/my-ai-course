# Master Post-Course Reference Guide & Capstone Blueprint

---

## 1. Complete Revision Guide
- **Day 1 (Tokenization Taxonomy)**: Computers process numbers, not words. Text is cut into tokens (words, chars, bytes, subwords). Word-level causes large vocabularies & OOV `<UNK>` errors; Char-level causes long sequence lengths.
- **Day 2 (Subword Algorithms)**: BPE merges frequent pairs (GPT series). WordPiece maximizes likelihood scores with `##` subword prefixes (BERT). SentencePiece operates on raw byte streams without pre-tokenization (T5, Llama).
- **Day 3 (Continuous Vector Embeddings)**: One-Hot vectors are sparse and orthogonal (zero semantic distance). Dense embeddings ($V \times D$) place words with similar meanings close together in continuous geometric space. Cosine similarity measures vector alignment.
- **Day 4 (Positional Encoding)**: Self-attention is permutation invariant (ignores word order). Positional encodings (sinusoidal sine/cosine or learned lookup) are added ($E + PE$) to stamp sequence order onto vectors.
- **Day 5 (Attention & Self-Attention)**: Solves static word ambiguity by updating vectors dynamically. Query ($Q$), Key ($K$), Value ($V$). Formula: $\text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$. Scaling by $\sqrt{d_k}$ prevents vanishing gradients.
- **Day 6 (Multi-Head & Masked Attention)**: Multi-Head Attention projects vectors into $h$ parallel representation subspaces ($d_k = d_{model} / h$). Causal masking sets upper-triangular scores to $-\infty$ prior to Softmax so tokens cannot look into the future during autoregressive decoding.
- **Day 7 (Transformer Architectures)**: Encoder-Only (BERT, bidirectional, classification/search). Decoder-Only (GPT-4, Llama 3, causal masked, generation/reasoning). Encoder-Decoder (T5, Whisper, cross-attention, translation/audio).

---

## 2. Text-Based Mind Map

```
                          TRANSFORMER & TOKENIZATION FOUNDATIONS
                                             │
      ┌──────────────────────────────────────┼──────────────────────────────────────┐
      ▼                                      ▼                                      ▼
TOKENIZATION STRATEGIES               VECTOR REPRESENTATIONS                  ATTENTION MECHANISMS
      │                                      │                                      │
  ├── Word-Level (High OOV)              ├── One-Hot (Sparse, 0 Dist)           ├── Self-Attention (QK^T / √d_k) V
  ├── Character-Level (Long Seq)         ├── Dense Embedding (V x D Matrix)     ├── Multi-Head (h Parallel Subspaces)
  ├── Byte-Level (256 Fixed)             ├── Cosine Similarity (A·B / ||A||||B||)├── Causal Masking (-inf fill)
  └── Subword Algorithms                 └── Positional Encodings               └── Cross-Attention (Q=Dec, K,V=Enc)
      ├── BPE (GPT)                          ├── Sinusoidal (Sine/Cosine)                   │
      ├── WordPiece (BERT)                   └── Learned / RoPE (Rotary)                    ▼
      └── SentencePiece (T5/Llama)                                                  ARCHITECTURES
                                                                                    ├── Encoder-Only (BERT)
                                                                                    ├── Decoder-Only (GPT/Llama)
                                                                                    └── Encoder-Decoder (T5)
```

---

## 3. Comparison Table 1: Self-Attention vs Cross-Attention vs Masked Attention

| Feature | Self-Attention | Masked Attention (Causal) | Cross-Attention |
| :--- | :--- | :--- | :--- |
| **Source of Query ($Q$)** | Input Sequence | Input Sequence | Decoder Hidden State |
| **Source of Key ($K$) & Value ($V$)** | Same Input Sequence | Same Input Sequence | Encoder Output Matrix |
| **Attention Mask** | Unmasked (Full Bidirectional) | Lower Triangular ($-\infty$ fill) | Usually Unmasked across Encoder |
| **Directionality** | Look at all past & future tokens | Look at past & present tokens only | Look across all source tokens |
| **Primary Use Case** | Text Understanding (Encoder) | Autoregressive Generation (Decoder) | Sequence Transduction / Translation |
| **Representative Model** | BERT, ViT | GPT-4, Llama 3, Claude 3 | T5, Whisper, BART |

---

## 4. Comparison Table 2: Encoder-Only vs Decoder-Only vs Encoder-Decoder

| Aspect | Encoder-Only | Decoder-Only | Encoder-Decoder |
| :--- | :--- | :--- | :--- |
| **Attention Type** | Bidirectional Self-Attention | Causal Masked Self-Attention | Self-Attention + Cross-Attention |
| **Training Objective** | Masked Language Modeling (MLM) | Causal Next-Token Prediction | Sequence-to-Sequence Loss |
| **Input/Output Trait** | Text in $\rightarrow$ Fixed Embedding / Label | Text in $\rightarrow$ Next Token Stream | Source Text in $\rightarrow$ Target Text out |
| **Best Tasks** | Search, Sentiment Analysis, NER | Chat, Reasoning, Code Generation | Translation, Summarization, Speech-to-Text |
| **Famous Models** | BERT, RoBERTa, DeBERTa | GPT-4, Llama 3, Mistral, Gemma | T5, BART, Whisper |

---

## 5. Comparison Table 3: BPE vs WordPiece vs SentencePiece

| Criterion | BPE (Byte Pair Encoding) | WordPiece | SentencePiece |
| :--- | :--- | :--- | :--- |
| **Merge Metric** | Max Co-occurrence Frequency | Max Likelihood / Mutual Info Score | Unigram Probability Pruning / BPE |
| **Building Direction** | Bottom-up (Chars $\rightarrow$ Subwords) | Bottom-up (Chars $\rightarrow$ Subwords) | Top-down (Corpus $\rightarrow$ Pruned Subwords) |
| **Pre-tokenization** | Required (Whitespace split) | Required (Whitespace split) | Not Required (Raw Byte Stream) |
| **Subword Marker** | `Ġ` (Space prefix) | `##` (Continuation suffix) | `_` (Lower block space character) |
| **Language Support** | Strong for spaced languages | Strong for spaced languages | Universal (CJK, Code, Non-spaced) |

---

## 6. Important Formulas

1. **Cosine Similarity**:
   $$\text{Cosine Similarity}(\vec{A}, \vec{B}) = \frac{\vec{A} \cdot \vec{B}}{\|\vec{A}\| \|\vec{B}\|}$$

2. **Sinusoidal Positional Encoding**:
   $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i / d_{model}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i / d_{model}}}\right)$$

3. **Scaled Dot-Product Attention**:
   $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

4. **Multi-Head Attention Head Dimension**:
   $$d_k = \frac{d_{model}}{h}$$

5. **Multi-Head Combination**:
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

---

## 7. Common Interview Questions & Answers

1. **Q: Why do we divide $Q K^T$ by $\sqrt{d_k}$ in Scaled Dot-Product Attention?**
   - **A**: For large values of $d_k$, the magnitude of the dot product grows large, pushing the Softmax function into regions with extremely small gradients. Scaling by $\sqrt{d_k}$ keeps variances at 1.0, ensuring stable gradient flow during backpropagation.
2. **Q: What is the difference between Self-Attention and Cross-Attention?**
   - **A**: In Self-Attention, $Q, K, V$ are projected from the same input sequence. In Cross-Attention, $Q$ comes from the target sequence in the Decoder, while $K$ and $V$ come from the output of the Encoder.
3. **Q: Why has the Decoder-Only architecture won the race for modern LLMs over Encoder-Decoder?**
   - **A**: Decoder-Only models simplify training by casting all tasks (QA, coding, translation, summarization) into a unified next-token prediction objective. They scale efficiently on unannotated text and exhibit emergent reasoning capabilities at large parameter scales.

---

## 8. Real-World Applications
- **ChatGPT & Claude**: Decoder-Only LLMs trained with BPE/SentencePiece tokenization for open-ended conversation and instruction following.
- **Google Search**: Encoder-Only models (BERT/MUM) for deep query understanding and document ranking.
- **Google Translate**: Encoder-Decoder sequence-to-sequence models using SentencePiece for multilingual translation.
- **OpenAI Whisper**: Encoder-Decoder Transformer processing raw audio spectrograms to generate text transcriptions.

---

## 9. Recommended Research Papers
1. **"Attention Is All You Need"** (Vaswani et al., 2017) — The original Transformer paper introducing Multi-Head Attention and Sinusoidal Positional Encoding.
2. **"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"** (Devlin et al., 2018) — Introducing Encoder-Only Masked Language Modeling.
3. **"Language Models are Unsupervised Multitask Learners"** (Radford et al., 2019) — GPT-2 paper establishing Decoder-Only scaling.
4. **"Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"** (Raffel et al., 2019) — T5 Encoder-Decoder framework.
5. **"Neural Machine Translation of Rare Words with Subword Units"** (Sennrich et al., 2016) — Introducing Byte Pair Encoding (BPE) to NLP.

---

## 10. Recommended YouTube Videos
- **3Blue1Brown**: *"Visualizing Attention, Transformer Neural Networks"* (Best visual geometric intuition!).
- **Andrej Karpathy**: *"Let's build GPT: from scratch, in code, spelled out."* (Building a complete GPT decoder in PyTorch).
- **Jay Alammar**: *"Illustrated Transformer"* & YouTube visual breakdowns.

---

## 11. Recommended Books
1. **"Build a Large Language Model (From Scratch)"** by Sebastian Raschka (Manning Publications).
2. **"Natural Language Processing with Transformers"** by Lewis Tunstall, Leandro von Werra, and Thomas Wolf (O'Reilly).
3. **"Deep Learning"** by Ian Goodfellow, Yoshua Bengio, and Aaron Courville (MIT Press).

---

## 12. Free Online Resources
- **Hugging Face Course**: [https://huggingface.co/course](https://huggingface.co/course) (Free interactive guide to tokenizers and transformers).
- **The Illustrated Transformer**: [https://jalammar.github.io/illustrated-transformer/](https://jalammar.github.io/illustrated-transformer/) (Visual guide by Jay Alammar).
- **PyTorch Tutorials**: [https://pytorch.org/tutorials](https://pytorch.org/tutorials) (Official documentation for `nn.Transformer` and attention modules).

---

## 13. Final Capstone Project Execution Guide

Run the capstone project script located at [code/capstone_mini_llm_pipeline.py](file:///Users/sanketbisne/my-ai-course/code/capstone_mini_llm_pipeline.py) using your virtual environment:

```bash
.venv/bin/python code/capstone_mini_llm_pipeline.py
```

### Key Modules Executed in Capstone:
1. `CapstoneTokenizer`: Build vocabulary from raw prompt.
2. `nn.Embedding`: Lookup 16D continuous vectors.
3. `SinusoidalPositionalEncoding`: Add sequence position signals.
4. `CausalMultiHeadAttention`: Compute 2-head Q, K, V self-attention with lower triangular causal masking.
5. `Linear LM Head`: Compute next-token logits and Softmax probabilities across vocabulary!
