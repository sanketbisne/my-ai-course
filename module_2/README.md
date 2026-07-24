# Module 2: Fine-Tuning Transformer Models in Practice

Welcome to **Module 2: Fine-Tuning Transformer Models in Practice**! This 7-day intensive bootcamp teaches both the theoretical foundations and hands-on PyTorch / Hugging Face implementations for fine-tuning DistilBERT, DistilGPT-2, and T5 models.

---

## 📅 Module 2 Navigation

| Section | Topic | Markdown Lesson | Python Script |
| :--- | :--- | :--- | :--- |
| **Preparation** | Transfer Learning, PEFT, LoRA & QLoRA | [Prep Chapter](preparation_transfer_learning_peft.md) | N/A |
| **Day 1** | Coding Attention from Scratch | [Day 1 Guide](days/day1_attention_from_scratch.md) | [code/day1_scaled_dot_attention.py](code/day1_scaled_dot_attention.py) |
| **Day 2** | Mini Transformer Block from Scratch | [Day 2 Guide](days/day2_transformer_block_from_scratch.md) | [code/day2_multihead_transformer_block.py](code/day2_multihead_transformer_block.py) |
| **Day 3** | Fine-Tuning DistilBERT (Trainer API) | [Day 3 Guide](days/day3_distilbert_imdb_sentiment.md) | [code/day3_distilbert_sentiment.py](code/day3_distilbert_sentiment.py) |
| **Day 4** | Custom PyTorch Loop & Checkpointing | [Day 4 Guide](days/day4_distilbert_custom_dataset.md) | [code/day4_distilbert_custom_classification.py](code/day4_distilbert_custom_classification.py) |
| **Day 5** | Fine-Tuning DistilGPT (Text Generation) | [Day 5 Guide](days/day5_distilgpt_customer_support.md) | [code/day5_distilgpt_text_generation.py](code/day5_distilgpt_text_generation.py) |
| **Day 6** | Fine-Tuning T5 (Seq2Seq Summarization) | [Day 6 Guide](days/day6_t5_summarization_and_qa.md) | [code/day6_t5_seq2seq_summarization.py](code/day6_t5_seq2seq_summarization.py) |
| **Day 7** | End-to-End Fine-Tuned App UI (Gradio) | [Day 7 Guide](days/day7_end_to_end_nlp_app.md) | [code/day7_gradio_fine_tuning_app.py](code/day7_gradio_fine_tuning_app.py) |
| **Final** | Master Revision, Tables & Capstone | [Post-Course Master Guide](post_course_reference_and_capstone.md) | [code/capstone_production_nlp_pipeline.py](code/capstone_production_nlp_pipeline.py) |

---

## ⚡ Quickstart & Code Execution

All scripts run out-of-the-box using the virtual environment:

```bash
# Navigate to workspace root
cd /Users/sanketbisne/my-ai-course

# Activate virtual environment
source .venv/bin/activate

# Execute Day 1 to Day 7 scripts:
python module_2/code/day1_scaled_dot_attention.py
python module_2/code/day2_multihead_transformer_block.py
python module_2/code/day3_distilbert_sentiment.py
python module_2/code/day4_distilbert_custom_classification.py
python module_2/code/day5_distilgpt_text_generation.py
python module_2/code/day6_t5_seq2seq_summarization.py
python module_2/code/day7_gradio_fine_tuning_app.py

# Execute Production Capstone Pipeline:
python module_2/code/capstone_production_nlp_pipeline.py
```

---

## 🎓 Structure of Every Daily Lesson
Each lesson in `days/` contains **all 15 required sections**:
1. Learning Goals
2. Beginner-Friendly Explanation (15 yo level, jargon defined)
3. Everyday Analogies
4. Visual Explanations (ASCII diagrams)
5. Deep Technical Explanation (math, intuition, pros/cons)
6. Coding Walkthroughs (Python, PyTorch, HF)
7. Attention / Model Coding
8. Fine-Tuning Walkthroughs
9. Hands-on Projects
10. Practice Questions (MCQ, Short-Answer, Coding, T/F, Scenario)
11. Detailed Answers
12. Interview Prep (Beginner, Intermediate, Advanced, System Design)
13. Common Mistakes
14. One-Page Cheat Sheet
15. Daily Revision Check ("What should I remember today?")
