# Day 2: Subword Tokenization Algorithms Deep Dive (BPE, WordPiece, SentencePiece)

---

## 1. Learning Goals
By the end of Day 2, you will be able to:
- Explain why subword tokenization is the industry standard for modern LLMs (ChatGPT, Llama, BERT).
- Understand and execute the step-by-step training algorithm for **Byte Pair Encoding (BPE)**.
- Differentiate between **BPE**, **WordPiece**, and **SentencePiece (Unigram)**.
- Identify how special subword markers like `##` (BERT) and `Ġ` (GPT) work.
- Train and test a subword tokenizer on text data in Python.

---

## 2. Beginner-Friendly Explanation
Yesterday we saw that word-level tokenization gets stuck on unknown words (`<UNK>`), while character-level tokenization makes text sequences way too long. 

How do we get the best of both worlds? **Subword Tokenization!**

Think about how you read a long unknown word in English, like **"un-forget-able"**. 
Even if you've never seen the whole word before, you recognize the sub-parts:
1. `"un"` = meaning "not"
2. `"forget"` = the core action
3. `"able"` = meaning "capable of"

Subword tokenization teaches the AI to break unknown words into familiar, reusable chunks!

Immediate Jargon Definitions:
- **Frequency Count**: Counting how many times pairs of characters appear next to each other in a text corpus.
- **Merge Rule**: A saved rule instructing the tokenizer to combine two adjacent tokens (e.g., `'t'` + `'h'` → `'th'`).
- **Whitespace Independence**: The ability of a tokenizer (like SentencePiece) to treat spaces as just another regular character, working across languages without spaces (like Chinese or Japanese).

---

## 3. Everyday Analogies

### Analogy: Cooking with Compound Ingredients
- **Word-Level**: Buying pre-made full frozen meals (Fast, but if you want something not on the menu, you're out of luck).
- **Character-Level**: Buying raw chemical elements like Carbon and Hydrogen (Can make anything, but takes forever to cook).
- **Subword-Level**: Buying common pantry items like flour, sugar, butter, and sauce (You can combine them effortlessly to make thousands of dishes!).

---

## 4. Visual Explanation

### How BPE Learns Subword Merges

```
Step 0: Start with individual characters
['l', 'o', 'w', 'e', 'r']   ['l', 'o', 'w', 'e', 's', 't']

Step 1: Count pairs → Most frequent pair is ('e', 'r')
Merge ('e', 'r') → 'er'

Step 2: Next pair ('e', 's') + ('s', 't') → Merge to 'est'
['l', 'o', 'w', 'er']      ['l', 'o', 'w', 'est']

Step 3: Merge ('l', 'o', 'w') → 'low'
['low', 'er']              ['low', 'est']

Resulting Vocabulary: ['low', 'er', 'est']
Now if the AI encounters new word 'lowest', it splits it into ['low', 'est']!
```

---

## 5. Deep Concept Explanation

### Algorithm Breakdown

#### 1. Byte Pair Encoding (BPE) — Used by GPT-2, GPT-4, Llama
- **Mechanism**: Bottom-up algorithm. Starts with all characters. Iteratively merges the most **frequently co-occurring pair** of tokens until the target vocabulary size is reached.
- **Space Prefix**: Uses special space indicators (e.g., `Ġ` in GPT tokenizers) to preserve word boundary context.

#### 2. WordPiece — Used by BERT
- **Mechanism**: Similar to BPE, but instead of merging based purely on raw frequency, it merges pairs that maximize the **likelihood score** (mutual information):
  $$\text{Score} = \frac{\text{Count}(A, B)}{\text{Count}(A) \times \text{Count}(B)}$$
- **Subword Prefix**: Uses `##` to denote that a subword is attached to the middle/end of a word (e.g., `["un", "##believ", "##ably"]`).

#### 3. SentencePiece (Unigram / BPE) — Used by T5, Llama, PaLM
- **Mechanism**: Operates directly on raw byte streams without requiring pre-tokenization or whitespace splitting. Treats spaces as visible characters (e.g., `_` / U+2581).
- **Unigram Loss**: Starts with a huge candidate vocabulary and iteratively *prunes* (removes) the least useful subwords based on language model loss reduction.

### Comparison Table

| Feature | BPE | WordPiece | SentencePiece |
| :--- | :--- | :--- | :--- |
| **Used In** | GPT-2/3/4, RoBERTa, Llama | BERT, DistilBERT | T5, Whisper, Gemma |
| **Merge Metric** | Max Frequency | Max Likelihood / Mutual Info | Unigram Pruning / Loss |
| **Pre-tokenization**| Requires space splitting | Requires space splitting | Raw Text / Language Agnostic |
| **Subword Marker** | `Ġ` (Space prefix) | `##` (Continuation prefix) | `_` (Lower block space) |

---

## 6. Practical Examples

1. **Example 1 (BPE Segmentation)**:
   - Input: `"playing"` → Tokens: `["play", "ing"]`.
2. **Example 2 (WordPiece Continuation Marker `##`)**:
   - Input: `"unaffordable"` → Tokens: `["un", "##afford", "##able"]`.
3. **Example 3 (SentencePiece Space Preservation)**:
   - Input: `"Hello World"` → Tokens: `["_Hello", "_World"]`.
4. **Example 4 (Handling Typos Gracefully)**:
   - Input: `"superrrrr"` → BPE splits into known pieces: `["super", "r", "r", "r", "r"]` instead of failing with `<UNK>`!
5. **Example 5 (Multilingual Tokenization)**:
   - Input: `"AI-powered"` → Tokens: `["AI", "-", "power", "ed"]`.

---

## 7. Python Demonstration

Run this code in [code/day2_subword_algorithms.py](file:///Users/sanketbisne/my-ai-course/code/day2_subword_algorithms.py):

```python
from collections import defaultdict, Counter
import re

def get_stats(vocab_freqs):
    pairs = defaultdict(int)
    for word, freq in vocab_freqs.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[symbols[i], symbols[i+1]] += freq
    return pairs

# Explanation:
# get_stats counts every adjacent symbol pair across the corpus vocabulary frequency map.
```

**Expected Output**:
```
Initial Vocabulary Frequencies:
{'h u g </w>': 8, 'h u g g i n g </w>': 20}
Merge step 1: ('h', 'u') -> hu (Count: 28)
Merge step 2: ('hu', 'g') -> hug (Count: 28)
Merge step 3: ('hug', 'g') -> hugg (Count: 20)
...
Final Merged Vocabulary: ['hug', 'hugging']
```

---

## 8. Mini Project: Subword Tokenizer Exploration
Run [code/day2_subword_algorithms.py](file:///Users/sanketbisne/my-ai-course/code/day2_subword_algorithms.py) to train BPE from scratch and inspect how Hugging Face GPT-2 and BERT tokenizers break down rare words!

---

## 9. Practice Questions

1. **Multiple-Choice**: Which algorithm uses the `##` prefix to indicate continuation subwords?
   - A) BPE
   - B) WordPiece
   - C) SentencePiece
   - D) Byte-level BPE
2. **True/False**: BPE starts with a massive vocabulary and deletes tokens, while SentencePiece Unigram starts with characters and merges them.
3. **Short-Answer**: Why is SentencePiece particularly beneficial for CJK (Chinese, Japanese, Korean) languages?
4. **Conceptual**: If you increase a tokenizer's vocabulary size from 10,000 to 100,000, what happens to average sequence length and embedding memory?

---

## 10. Answers
1. **B** - WordPiece (used by BERT) uses `##` for continuation subwords.
2. **False** - BPE starts small with characters and *merges* them up; Unigram starts large and *prunes* down.
3. **Answer**: CJK languages do not use spaces between words. SentencePiece operates directly on raw bytes/characters without needing space pre-tokenization.
4. **Answer**: Sequence length decreases (fewer tokens per sentence), but embedding memory increases significantly due to the larger lookup matrix ($V \times D$).

---

## 11. Interview Questions

### Beginner
- **Q**: What is the difference between BPE and WordPiece?
- **A**: BPE merges candidate pairs purely based on highest co-occurrence frequency, whereas WordPiece merges pairs that maximize the statistical likelihood score of the training corpus.

### Intermediate
- **Q**: Why do modern models like Llama 3 use large subword vocabularies (e.g., 128,000 tokens)?
- **A**: Larger subword vocabularies shorten input sequence lengths by representing complex words, code snippets, and non-English text in fewer tokens, improving context efficiency and generation speed.

---

## 12. Common Mistakes
- **Mistake 1**: Assuming `##` is part of the actual word spelling. (It is purely a visual marker used by WordPiece to indicate continuation).
- **Mistake 2**: Expecting BPE tokenizers trained on English to tokenize code or non-English text efficiently.

---

## 13. Cheat Sheet
- **BPE**: Frequency-based bottom-up merging (GPT series).
- **WordPiece**: Likelihood-based bottom-up merging with `##` prefix (BERT).
- **SentencePiece**: Top-down unigram pruning / raw text byte stream (T5, Llama).
- **Key Advantage**: Zero `<UNK>` errors while keeping sequence lengths manageable!

---

## 14. Revision: What Should I Remember?
- *"Subword tokenization breaks unknown words into familiar, reusable pieces so the AI never gets stuck!"*
