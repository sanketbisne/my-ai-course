# Day 6: Fine-Tuning T5 for Text-to-Text Summarization & Q&A

---

## 1. Learning Goals
By the end of Day 6, you will be able to:
- Explain T5's **Text-to-Text** unified architecture.
- Format input datasets using task-specific prefix strings (`summarize:`, `translate:`).
- Configure `DataCollatorForSeq2Seq` and `Seq2SeqTrainer`.
- Evaluate generated text quality using **ROUGE** and **BLEU** metrics.
- Fine-tune T5-small for text summarization and execute beam search generation.

---

## 2. Beginner-Friendly Explanation
On Day 3, we studied Encoders (Readers). On Day 5, we studied Decoders (Writers). Today, we combine both into **T5 (Encoder-Decoder)**—the ultimate universal converter!

T5 redefines every NLP task as a **Text-to-Text** problem:
- **Summarization**: Input: `"summarize: Long article..."` $\rightarrow$ Output: `"Short summary."`
- **Translation**: Input: `"translate English to German: Hello"` $\rightarrow$ Output: `"Hallo"`
- **Question Answering**: Input: `"question: What is capital of France? context: Paris is..."` $\rightarrow$ Output: `"Paris"`

Technical Terms Defined:
- **T5 (Text-to-Text Transfer Transformer)**: An Encoder-Decoder model where both inputs and outputs are always text strings.
- **Task Prefix**: A short command string added to the front of input text instructing T5 which task to perform.
- **ROUGE Score**: A metric measuring overlapping words between generated summaries and reference human summaries.
- **Beam Search**: A generation algorithm that explores multiple high-probability word paths in parallel instead of committing to one word at a time.

---

## 3. Everyday Analogies
- **T5 = Universal Translator Device**: Imagine a magical device with a dial. Set the dial to "Summarize", feed in a 500-page book, and out comes a 1-page cheat sheet! Set the dial to "Translate", feed in English, out comes Spanish!

---

## 4. Visual Explanation

```
Input String: "summarize: Autonomous vehicles use computer vision to navigate."
                                │
                                ▼
                       [ T5 ENCODER ]
                                │
                      (Bidirectional Context)
                                │
                                ▼
                   [ CROSS-ATTENTION LINK ]
                                │
                                ▼
                       [ T5 DECODER ]
                                │
                      (Causal Autoregressive)
                                │
                                ▼
Target Summary Output: "Autonomous vehicles navigate using computer vision."
```

---

## 5. Deep Technical Explanation

### ROUGE Metric Formulas
ROUGE (Recall-Oriented Understudy for Gisting Evaluation) evaluates overlap:
- **ROUGE-1**: Overlap of unigrams (single words).
- **ROUGE-2**: Overlap of bigrams (two-word pairs).
- **ROUGE-L**: Longest Common Subsequence (LCS) overlap.

$$\text{ROUGE-N Recall} = \frac{\text{Count}(\text{matching N-grams})}{\text{Count}(\text{N-grams in reference summary})}$$

$$\text{ROUGE-N Precision} = \frac{\text{Count}(\text{matching N-grams})}{\text{Count}(\text{N-grams in generated summary})}$$

$$\text{ROUGE-N F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## 6. Coding Walkthrough

Run this code in [code/day6_t5_seq2seq_summarization.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day6_t5_seq2seq_summarization.py):

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq

tokenizer = AutoTokenizer.from_pretrained("t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")

# Preprocessing with Prefixing
prefix = "summarize: "

def preprocess(examples):
    inputs = [prefix + doc for doc in examples["article"]]
    model_inputs = tokenizer(inputs, max_length=128, truncation=True)
    labels = tokenizer(text_target=examples["summary"], max_length=32, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
```

**Expected Output**:
```
Starting T5 Seq2Seq Fine-Tuning...
Original Text: 'summarize: Autonomous self-driving cars rely on computer vision...'
Generated T5 Summary: 'Autonomous self-driving cars rely on computer vision to navigate urban traffic.'
```

---

## 7. Attention & Cross-Attention Mechanics
T5 Encoder uses unmasked bidirectional self-attention. T5 Decoder uses causal self-attention + cross-attention into encoder features.

---

## 8. Fine-Tuning Walkthrough: T5
See full script in [code/day6_t5_seq2seq_summarization.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day6_t5_seq2seq_summarization.py).

---

## 9. Hands-on Project: Day 6
**Goal**: Fine-tune T5-small on text summarization using `Seq2SeqTrainer` and evaluate output generation with beam search decoding.
- Run [code/day6_t5_seq2seq_summarization.py](file:///Users/sanketbisne/my-ai-course/module_2/code/day6_t5_seq2seq_summarization.py).

---

## 10. Practice Questions

1. **MCQ**: What is the primary architectural innovation of T5?
   - A) It removes attention layers
   - B) It treats every NLP task as a Text-to-Text problem using prefixes
   - C) It only works on 8-bit images
   - D) It uses character tokenization exclusively
2. **True/False**: In T5 target preprocessing, labels are tokenized using `tokenizer(text_target=...)`.
3. **Coding Exercise**: Write the code to generate text with T5 using Beam Search with 4 beams.
4. **Short Answer**: What is the difference between ROUGE-1 and ROUGE-L?
5. **Scenario**: Your fine-tuned T5 summary repeats the input text verbatim. How do you fix it?

---

## 11. Answers
1. **B** - T5 casts all tasks (translation, summarization, Q&A, classification) into a unified text input $\rightarrow$ text output format.
2. **True** - Target summaries must be tokenized with `text_target` so decoder labels align with target vocabulary IDs.
3. **Answer**: `model.generate(input_ids, num_beams=4, early_stopping=True, max_length=50)`.
4. **Answer**: ROUGE-1 measures single word overlap; ROUGE-L measures the Longest Common Subsequence of words, capturing sentence structure flow.
5. **Answer**: Increase `min_length` constraint, add `repetition_penalty=1.2`, and decrease learning rate during fine-tuning.

---

## 12. Interview Questions

### Beginner
- **Q**: What is the purpose of task prefixes in T5?
- **A**: Task prefixes (e.g., `"summarize:"`, `"translate English to German:"`) instruct the single unified model which downstream task and output format to execute.

### Intermediate
- **Q**: How does `Seq2SeqTrainer` differ from standard `Trainer` in Hugging Face?
- **A**: `Seq2SeqTrainer` includes specialized arguments (`predict_with_generate=True`) that trigger `model.generate()` during evaluation, decoding generated tokens into text strings to compute metrics like ROUGE and BLEU.

---

## 13. Common Mistakes
- **Mistake 1**: Forgetting to add `predict_with_generate=True` in `Seq2SeqTrainingArguments`, causing ROUGE evaluation to run on raw logits instead of generated text.
- **Mistake 2**: Forgetting the task prefix `"summarize: "` during inference.

---

## 14. Cheat Sheet
- **Architecture**: Encoder-Decoder (Text-to-Text).
- **Collator**: `DataCollatorForSeq2Seq(tokenizer, model=model)`.
- **Metrics**: ROUGE-1, ROUGE-2, ROUGE-L, BLEU.
- **Prefixes**: `"summarize: "`, `"translate English to German: "`.

---

## 15. Revision: What Should I Remember Today?
- *"T5 treats every NLP problem as text-in, text-out connected via cross-attention!"*
