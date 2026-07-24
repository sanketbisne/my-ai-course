# Module 2 Preparation Chapter: Foundations of Transfer Learning & PEFT

Welcome to **Module 2: Fine-Tuning Transformer Models in Practice**! Before writing a single line of training code, this preparation chapter establishes essential concepts, trade-offs, and industry workflows.

---

## 1. What is Transfer Learning?
**Transfer Learning** is a machine learning technique where a model trained on a massive general task (e.g., reading half the Internet) is repurposed as the starting point for a specific target task (e.g., classifying medical diagnosis reports).

### Everyday Analogy
Imagine hiring a chef.
- **Training from scratch**: Taking a baby who knows nothing, teaching them language, basic arithmetic, knife skills, food safety, and culinary history over 20 years just to make a pizza.
- **Transfer Learning**: Hiring a master chef who already has 15 years of general culinary experience, and spending 2 days teaching them your restaurant's specific family pizza recipe!

---

## 2. Why Don't We Train GPT or BERT from Scratch?
1. **Data Requirements**: Training a model like GPT-3 or Llama 3 requires trillions of tokens of text (terabytes of raw data). Most companies only have a few thousand examples of their specific business domain.
2. **Compute & Cost**: Training a modern LLM from scratch requires thousands of high-end GPUs (NVIDIA H100s) running for weeks or months, costing **$5 Million to $50+ Million**. Fine-tuning takes minutes or hours on 1 GPU for **$1 to $50**!
3. **Environmental Impact**: Pretraining emits hundreds of tons of carbon. Fine-tuning is energy efficient and eco-friendly.

---

## 3. What is a Pretrained Model?
A **Pretrained Model** is a neural network whose parameters (weights and biases) have already been trained on massive datasets using self-supervised learning (such as predicting missing words or next words).

Popular Pretrained Base Models:
- **DistilBERT / BERT**: Pretrained on Wikipedia and BookCorpus to understand sentence structure and semantics.
- **DistilGPT / GPT-2**: Pretrained on OpenWebText to generate fluent continuation text.
- **T5 (Text-to-Text Transfer Transformer)**: Pretrained on the C4 (Colossal Clean Crawled Corpus) dataset to convert any text input into text output.

---

## 4. Why is Fine-Tuning Needed?
While pretrained models possess vast general language knowledge, they lack **domain specificity**, **custom formatting**, and **task specialization**.

Fine-tuning updates the pretrained model's weights on a smaller, curated dataset so that it excels at a specific task:
- Classifying customer support emails into "Billing", "Technical", or "Shipping".
- Generating responses in your brand's specific tone and vocabulary.
- Summarizing medical discharge notes following strict clinical templates.

---

## 5. When to Fine-Tune vs When NOT to Fine-Tune

### When to Fine-Tune:
- You need a specific style, tone, or rigid output format (JSON schemas, custom classification labels).
- You want to reduce latency and API costs by using a small local model (e.g., DistilBERT with 66M parameters instead of querying GPT-4 via API).
- You need to run models on-premise for privacy, security, or compliance (HIPAA, GDPR).

### When NOT to Fine-Tune:
- You need access to constantly changing real-time data (use **RAG** instead!).
- You have fewer than 50 examples (use **Prompt Engineering** instead!).
- You are trying to teach the model static factual knowledge that changes frequently.

---

## 6. Comparing AI Customization Techniques

| Technique | Primary Goal | Requires GPUs? | Data Needed | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Prompt Engineering** | Direct existing model behavior via instructions | No | 0 to 5 examples | Quick prototypes, basic Q&A |
| **RAG (Retrieval-Augmented Generation)** | Connect model to external knowledge bases | No (for basic setup) | Unstructured docs | Real-time data, internal wikis |
| **Fine-Tuning (Task Specific)** | Adapt model weights for specialized task/style | Yes | 100 to 10,000+ pairs | Classification, exact formats |
| **Instruction Tuning** | Teach base model to follow commands (Chat) | Yes (High GPU) | 50,000+ Q&A pairs | Converting base LLMs into Chatbots |
| **Continued Pretraining** | Adapt model vocabulary to raw domain corpus | Yes (Very High GPU) | Gigabytes of text | Legal/Medical jargon integration |

---

## 7. Overview of PEFT, LoRA, and QLoRA

### Full Fine-Tuning
Modifies **100% of all parameters** in the network.
- *Pros*: Maximum performance adaptivity.
- *Cons*: Extremely high GPU VRAM requirement; creates a full copy of the giant model for every downstream task.

### PEFT (Parameter-Efficient Fine-Tuning)
Freezes 99% of the pretrained model parameters and only trains a tiny set of additional adapter parameters (typically 0.1% to 1% of total parameters).

### LoRA (Low-Rank Adaptation)
Decomposes weight updates $\Delta W$ into two low-rank matrices $A$ and $B$:
$$W_{\text{new}} = W_{\text{base}} + (A \times B)$$
Where $W_{\text{base}}$ is frozen $[d \times k]$, $A$ is $[d \times r]$, and $B$ is $[r \times k]$ with rank $r \ll d$.
- Reduces trainable parameters by **99%** while matching full fine-tuning accuracy!

### QLoRA (Quantized LoRA)
Quantizes the frozen base model weights into **4-bit NormalFloat (NF4)** precision while training 16-bit LoRA adapter matrices.
- Enables fine-tuning a 7B parameter LLM on a single consumer GPU (e.g., RTX 3090 / 4090 with 24GB VRAM)!

---

## 8. GPU Requirements & Cost Considerations

| Model Size | Full Fine-Tuning VRAM | LoRA (16-bit) VRAM | QLoRA (4-bit) VRAM | Recommended GPU |
| :--- | :--- | :--- | :--- | :--- |
| **DistilBERT (66M)** | ~2 GB | < 1 GB | < 1 GB | Any free T4 (Google Colab) |
| **DistilGPT-2 (82M)**| ~2.5 GB | < 1 GB | < 1 GB | Any free T4 (Google Colab) |
| **T5-Small (60M)** | ~2 GB | < 1 GB | < 1 GB | Any free T4 (Google Colab) |
| **Llama 3 (8B)** | ~64 GB (A100) | ~16 GB | ~8 GB | RTX 3090 / A10G |

---

## 9. Typical Industry Fine-Tuning Workflow

```
   1. PROBLEM DEFINITION & TASK TYPE SELECTION
      (Classification? Text Generation? Summarization?)
                           │
                           ▼
   2. DATASET PREPARATION & TOKENIZATION
      (Format CSV/JSON, clean text, tokenize into PyTorch Datasets)
                           │
                           ▼
   3. MODEL SELECTION & HYPERPARAMETER CONFIGURATION
      (Select DistilBERT / DistilGPT / T5, configure learning rate & epochs)
                           │
                           ▼
   4. TRAINING & EVALUATION LOOP
      (Execute Trainer API or PyTorch loop, monitor loss & validation metrics)
                           │
                           ▼
   5. MODEL CHECKPOINT SAVING & EXPORT
      (Save model weights & tokenizer to disk or Hugging Face Hub)
                           │
                           ▼
   6. INFERENCE & PRODUCTION DEPLOYMENT
      (Deploy via FastAPI / Gradio / Streamlit UI)
```
