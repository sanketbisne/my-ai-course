# Module 2 Master Reference Guide & Production Capstone

---

## 1. Complete Revision Notes
- **Prep (Transfer Learning & PEFT)**: Pretrained models save $10M+ pretraining costs. Fine-tuning adapts pretrained weights on domain data. PEFT/LoRA freezes 99% of parameters and trains tiny low-rank adapter matrices $A \times B$. QLoRA quantizes base weights to 4-bit (NF4).
- **Day 1 (Scaled Dot Attention)**: $\text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$. Scaling by $\sqrt{d_k}$ prevents vanishing Softmax gradients.
- **Day 2 (Transformer Block)**: MHA + Residual Connections ($X + f(X)$) + LayerNorm + FFN ($d_{model} \to 4d_{model} \to d_{model}$). Residuals provide gradient highways.
- **Day 3 (DistilBERT Fine-Tuning)**: 66M parameter encoder model. Sequence Classification head on `[CLS]` token. `DataCollatorWithPadding` pads batches dynamically.
- **Day 4 (Custom PyTorch Loop)**: Custom `Dataset` class (`__len__`, `__getitem__`), `DataLoader`, `AdamW` optimizer, learning rate warmup schedulers, `clip_grad_norm_`, and `save_pretrained`.
- **Day 5 (DistilGPT Text Generation)**: Causal Language Modeling (`mlm=False`). Generation controls: Temperature (randomness), Top-$k$, Top-$p$ Nucleus sampling (cumulative prob cutoff), Repetition penalty.
- **Day 6 (T5 Summarization & Q&A)**: Unified Text-to-Text framework using task prefixes (`summarize:`). `Seq2SeqTrainer` and ROUGE metric evaluation (ROUGE-1, ROUGE-2, ROUGE-L).
- **Day 7 (End-to-End Web App)**: Gradio/Streamlit UI deployment. `model.eval()` and `with torch.no_grad():` for fast inference.

---

## 2. Text-Based Mind Map

```
                         FINE-TUNING TRANSFORMER MODELS IN PRACTICE
                                             │
      ┌──────────────────────────────────────┼──────────────────────────────────────┐
      ▼                                      ▼                                      ▼
MODELS & ARCHITECTURES               FINE-TUNING WORKFLOWS                   OPTIMIZATION & DEPLOYMENT
      │                                      │                                      │
  ├── DistilBERT (Encoder / Classif)     ├── Data Prep (PyTorch Dataset/HF)      ├── PEFT / LoRA / QLoRA (4-bit NF4)
  ├── DistilGPT (Decoder / Gen)          ├── Dynamic Batching (DataCollators)   ├── Mixed Precision (fp16 / bf16)
  └── T5 (Seq2Seq / Text-to-Text)        ├── Trainer & Custom PyTorch Loops      ├── Gradient Accumulation & Clipping
                                         └── Evaluation (Accuracy, F1, ROUGE)   └── Production UI (Gradio / FastAPI)
```

---

## 3. Fine-Tuning Workflow Diagram

```
[ Raw CSV/JSON ] ──► [ PyTorch Dataset ] ──► [ Tokenizer ] ──► [ Data Collator ]
                                                                      │
                                                                      ▼
[ Saved Checkpoint ] ◄── [ Validation Metrics ] ◄── [ Trainer / Loop ] ◄── [ Base Model ]
         │
         ▼
[ Gradio / FastAPI Web UI ] ──► [ Production Inference ]
```

---

## 4. Comparison Table 1: DistilBERT vs BERT

| Feature | DistilBERT | BERT-base |
| :--- | :--- | :--- |
| **Parameters** | 66 Million | 110 Million |
| **Transformer Layers** | 6 Layers | 12 Layers |
| **Speed & Memory** | 60% Faster, 40% Less VRAM | Baseline Standard |
| **Performance Retained**| 97% of BERT accuracy | 100% Baseline |
| **Best For** | High-throughput production, mobile | Benchmark leaderboard accuracy |

---

## 5. Comparison Table 2: DistilGPT vs GPT-2

| Feature | DistilGPT-2 | GPT-2 (Base) |
| :--- | :--- | :--- |
| **Parameters** | 82 Million | 124 Million |
| **Transformer Layers** | 6 Layers | 12 Layers |
| **Context Window** | 1,024 Tokens | 1,024 Tokens |
| **Primary Task** | Fast text generation, dialog | Baseline Causal Generation |

---

## 6. Comparison Table 3: T5 vs BART

| Feature | T5 (Text-to-Text Transfer Transformer) | BART (Bidirectional & Auto-Regressive) |
| :--- | :--- | :--- |
| **Architecture** | Encoder-Decoder | Encoder-Decoder |
| **Task Framing** | Explicit prefix string (`summarize:`) | Denoising Autoencoder (Infilling) |
| **Pretraining Loss** | Span corruption | Sentence shuffling & document corrupt |
| **Best For** | Multitask sequence-to-sequence | Summarization, Translation |

---

## 7. Comparison Table 4: Encoder-Only vs Decoder-Only vs Encoder-Decoder

| Aspect | Encoder-Only (DistilBERT) | Decoder-Only (DistilGPT) | Encoder-Decoder (T5) |
| :--- | :--- | :--- | :--- |
| **Attention Mask** | Unmasked (Bidirectional) | Causal Masked (Unidirectional)| Self-Attn + Cross-Attn |
| **Input/Output** | Text $\to$ Categorical Label | Prompt $\to$ Continuation Text | Text $\to$ Generated Text |
| **Best Tasks** | Classification, Sentiment | Creative writing, Chat | Summarization, Translation |

---

## 8. Hyperparameter Cheat Sheet

- **Learning Rate ($\eta$)**: 
  - Encoder Fine-Tuning: `2e-5` to `5e-5`.
  - Decoder Fine-Tuning: `1e-5` to `5e-5`.
  - LoRA Adapter Training: `1e-4` to `3e-4`.
- **Batch Size**: `8`, `16`, `32` (or small batch `2-4` + Gradient Accumulation).
- **Epochs**: `2` to `4` (Transformers overfit quickly on small datasets!).
- **Weight Decay**: `0.01` (Prevents weight growth, regularizes model).
- **Warmup Ratio**: `0.05` to `0.1` (Gradually ramps up LR over first 5-10% steps).
- **Scheduler**: `linear` or `cosine` decay.
- **Gradient Clipping**: `max_norm = 1.0` (Prevents exploding gradients).
- **Gradient Accumulation**: `gradient_accumulation_steps = 4` (Simulates batch size 32 with physical batch size 8).

---

## 9. Evaluation Metrics Breakdown

1. **Accuracy**: Percentage of correct predictions ($\frac{TP + TN}{\text{Total}}$). Best for balanced classification.
2. **Precision**: $\frac{TP}{TP + FP}$. Minimizes false positives (e.g., Spam detection).
3. **Recall**: $\frac{TP}{TP + FN}$. Minimizes false negatives (e.g., Disease diagnosis).
4. **F1 Score**: Harmonic mean $2 \times \frac{P \times R}{P + R}$. Best metric for imbalanced classification.
5. **BLEU (Bilingual Evaluation Understudy)**: Measures exact n-gram precision for translation.
6. **ROUGE**: Measures n-gram recall and LCS overlap for summarization.
7. **Perplexity (PPL)**: $e^{\text{Cross-Entropy Loss}}$. Measures text generation uncertainty (Lower is better!).

---

## 10. GPU Memory Optimization Techniques

1. **Mixed Precision (`fp16` / `bf16`)**:
   - Converts weights/activations from 32-bit floats to 16-bit floats, cutting VRAM by 50% and doubling speed on Tensor Cores.
2. **Gradient Checkpointing**:
   - Drops intermediate layer activations during forward pass and recomputes them on-the-fly during backward pass, saving up to 70% VRAM.
3. **DeepSpeed / ZeRO**:
   - Partitioning optimizer states (ZeRO-1), gradients (ZeRO-2), and parameters (ZeRO-3) across multiple GPUs.
4. **Quantization (4-bit / 8-bit)**:
   - Compressing 16-bit weights to 4-bit NormalFloat (NF4) for low-memory QLoRA training.

---

## 11. Production Deployment Guide

1. **Saving Artifacts**:
   ```python
   model.save_pretrained("./my_saved_model")
   tokenizer.save_pretrained("./my_saved_model")
   ```
2. **Hugging Face Hub Push**:
   ```python
   model.push_to_hub("my-username/my-fine-tuned-model")
   ```
3. **FastAPI Microservice Example**:
   ```python
   from fastapi import FastAPI
   app = FastAPI()
   
   @app.post("/predict")
   def predict(text: str):
       return engine.predict(text)
   ```
4. **Docker Overview**:
   Package Python environment, PyTorch, model artifacts, and FastAPI server into a reproducible container image.

---

## 12. Real-World Industry Case Studies

1. **Customer Support**: Fine-tuning DistilBERT to classify inbound ticket intents and routing them to specialized agents automatically.
2. **Banking & Finance**: Fine-tuning BERT on SEC financial filings for earnings call sentiment analysis.
3. **Healthcare**: Fine-tuning T5 on clinical records to generate concise medical discharge summaries.
4. **Legal Tech**: Fine-tuning models on contracts to extract liability clause tags.
5. **E-Commerce Search**: Fine-tuning bi-encoders on product catalog queries to improve semantic search ranking.
6. **Recommendation Systems**: Fine-tuning transformer models on user click sequence logs to predict next item views.
7. **Document Understanding**: Fine-tuning LayoutLM on invoice images to extract total amounts and line items.

---

## 13. Recommended Research Papers
1. **"LoRA: Low-Rank Adaptation of Large Language Models"** (Hu et al., 2021) — The foundational paper on PEFT.
2. **"QLoRA: Efficient Finetuning of Quantized LLMs"** (Dettmers et al., 2023) — 4-bit quantization fine-tuning.
3. **"DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter"** (Sanh et al., 2019).
4. **"Deep Residual Learning for Image Recognition"** (He et al., 2015) — Explaining residual connections ($X + f(X)$).

---

## 14. Recommended YouTube Playlists
- **Hugging Face**: *"Hugging Face Course & Fine-Tuning Tutorials"*.
- **Andrej Karpathy**: *"Neural Networks: Zero to Hero"*.
- **Umar Jamil**: *"LoRA & QLoRA Explained & Implemented from Scratch"*.

---

## 15. Recommended GitHub Repositories
- `huggingface/transformers`: State-of-the-art Machine Learning for Pytorch, TensorFlow, and JAX.
- `huggingface/peft`: Parameter-Efficient Fine-Tuning methods.
- `bitsandbytes`: 4-bit & 8-bit quantization engine.

---

## 16. Free Online Resources
- **Hugging Face Course**: [https://huggingface.co/course/chapter3](https://huggingface.co/course/chapter3) (Fine-tuning a pretrained model).
- **PyTorch Fine-Tuning Guide**: [https://pytorch.org/tutorials/beginner/text_sentiment_ngrams_tutorial.html](https://pytorch.org/tutorials/beginner/text_sentiment_ngrams_tutorial.html).

---

## 17. Final Capstone Project Execution Guide

Run the capstone production pipeline script:

```bash
.venv/bin/python module_2/code/capstone_production_nlp_pipeline.py
```

### Capstone Architecture:
1. Ingest customer support intent dataset.
2. Tokenize with `DataCollatorWithPadding`.
3. Fine-tune `DistilBERT` sequence classifier.
4. Evaluate Accuracy & F1 metric.
5. Export model & tokenizer to `./capstone_exported_model`.
6. Run `ProductionInferenceEngine` wrapper to execute real-time intent predictions!
