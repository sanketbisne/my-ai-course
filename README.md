# AI & Large Language Models Master Course

This repository contains modular, hands-on course modules designed to master AI, Large Language Models (LLMs), Transformer architectures, and fine-tuning from first principles to production deployment.

---

## 📚 Course Modules Catalog

### 🟢 [Module 1: Transformer Architecture & Tokenization Foundations](module_1/README.md)
A structured 7-day intensive bootcamp covering:
- **Day 1**: Tokenization Taxonomy & Basics (Word, Character, Byte, Subword)
- **Day 2**: Advanced Subword Algorithms (BPE, WordPiece, SentencePiece)
- **Day 3**: Words to Vectors — Continuous Embeddings & High-Dimensional Space
- **Day 4**: Order & Sequence — Sinusoidal & Learned Positional Encoding
- **Day 5**: Attention Mechanics & Scaled Dot-Product Self-Attention
- **Day 6**: Multi-Head Attention & Causal Masking
- **Day 7**: The Complete Transformer Ecosystem (Encoder, Decoder, Cross-Attention)
- **Post-Course Reference & Capstone**: Master revision guide, text mind map, 3 comparison tables, key formulas, interview Q&As, resources, and an end-to-end Python capstone project.

### 🔵 [Module 2: Fine-Tuning Transformer Models in Practice](module_2/README.md)
A structured 7-day intensive bootcamp covering:
- **Preparation Chapter**: Transfer Learning, Pretrained Models, Fine-Tuning vs Prompting vs RAG vs Instruction Tuning, PEFT / LoRA / QLoRA, GPU VRAM requirements, cost estimation, and production workflows.
- **Day 1**: Coding Scaled Dot-Product Attention from Scratch in PyTorch.
- **Day 2**: Building a Complete Mini Transformer Block (MHA, Residual Add & Norm, FFN).
- **Day 3**: Fine-Tuning DistilBERT on IMDb Sentiment Analysis (Trainer API).
- **Day 4**: Fine-Tuning DistilBERT on Custom Datasets & PyTorch Custom Training Loop.
- **Day 5**: Fine-Tuning DistilGPT for Causal Language Generation (Sampling, Temp, Top-$k$, Top-$p$).
- **Day 6**: Fine-Tuning T5 for Text-to-Text Tasks (Summarization, Q&A, ROUGE metric).
- **Day 7**: End-to-End Fine-Tuned Web Application UI (Gradio / Streamlit).
- **Post-Course Reference & Capstone**: 17 summary sections (revision notes, mind map, workflow diagrams, 4 comparison tables, hyperparameter cheat sheet, metrics, GPU optimization, production deployment, 7 case studies, papers, playlists, repos, resources, and capstone pipeline).

---

## ⚡ Quickstart & Code Execution

```bash
# Navigate to workspace root
cd /Users/sanketbisne/my-ai-course

# Activate Python virtual environment
source .venv/bin/activate

# Execute Module 1 Capstone Project
python module_1/code/capstone_mini_llm_pipeline.py

# Execute Module 2 Capstone Production Pipeline
python module_2/code/capstone_production_nlp_pipeline.py
```
