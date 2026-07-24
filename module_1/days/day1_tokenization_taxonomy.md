# Day 1: Words to Numbers — Tokenization Taxonomy & Fundamentals

---

## 1. Learning Goals
By the end of Day 1, you will be able to:
- Explain why computers cannot process human words directly and need numbers.
- Define what a **token** and a **tokenizer** are in plain English.
- Compare the 4 main tokenization strategies: **Word-level**, **Character-level**, **Byte-level**, and **Subword-level**.
- Explain the concept of **Out-Of-Vocabulary (OOV)** words and why vocabulary size is a crucial tradeoff.
- Build your own dictionary-based tokenizer in Python from scratch.

---

## 2. Beginner-Friendly Explanation
Imagine you want to teach a robot how to read your favorite storybook. Robots do not have human eyes or brains that understand letters like 'A', 'B', or words like "apple". Robots only understand **numbers** (1s and 0s).

Before a Large Language Model (like ChatGPT or Gemini) can read your text, we must convert your words into numbers.

Here are the key technical terms explained immediately:

- **Token**: A single piece of text that a computer processes. A token can be a whole word ("cat"), a piece of a word ("ing"), a single letter ("c"), or a punctuation mark ("!").
- **Tokenizer**: A small helper program that cuts up long text into tokens and assigns a unique number ID to each token.
- **Vocabulary (Vocab)**: The official dictionary of all tokens the AI model knows. If a token is in the vocabulary, it has a unique ID (e.g., "apple" = 402).
- **Out-Of-Vocabulary (OOV)**: Any word or symbol that is NOT in the tokenizer's dictionary. If the AI sees a word it doesn't know, it gets confused!

---

## 3. Everyday Analogies

### Analogy 1: Tokenization is like Lego Blocks
- If you build a toy house with **large pre-made rooms** (Word-level), it's fast, but if someone asks for a room shape you don't have, you can't build it.
- If you build a toy house with **individual single tiny studs** (Character-level), you can build *anything*, but it takes thousands of tiny bricks.
- **Subword tokenization** is using smart medium-sized Lego bricks—combining speed and infinite building flexibility!

### Analogy 2: Vocabulary as a Coat Check Room
When you go to a coat check at a theater, the clerk takes your coat and gives you a numbered tag (e.g., Tag #42). The AI model doesn't carry your heavy coat around; it only keeps track of Tag #42!

---

## 4. Visual Explanation

```
Raw Text Input:
"Transformers are fast!"
           ↓
    [ TOKENIZER ]
           ↓
Tokens Cut:
["Transformers", "are", "fast", "!"]
           ↓
Vocabulary ID Lookup:
[ 4892,          104,   819,    5 ]
           ↓
   [ TRANSFORMER AI ]
```

### The Taxonomy of Tokenization

```
                      Taxonomy of Tokenization
                                 │
     ┌───────────────────────────┼───────────────────────────┐
     ▼                           ▼                           ▼
Word-Level                  Character-Level              Byte-Level
"Transformers" "are"        "T" "r" "a" "n" "s"...      0x54 0x72 0x61...
(Vocab: Huge 1M+)          (Vocab: Small ~100)          (Vocab: Exact 256)
(Issue: High OOV)          (Issue: Huge Sequences)      (Issue: Long & Complex)
```

---

## 5. Deep Concept Explanation

### How It Works Internally
1. **Splitting Step**: The raw string is segmented based on predefined rules (whitespace, punctuation, or byte patterns).
2. **Numerical Mapping Step**: Each token string is looked up in a hash map (`token -> integer_id`).
3. **Special Tokens Addition**: Special control markers are added (e.g., `[CLS]` for start of sequence, `[SEP]` for boundary, `<PAD>` for padding).

### Why Researchers Designed It This Way
Early NLP models used raw word dictionaries. But human languages have millions of words, typos, slang ("slayyy"), and compound words ("neuroarchitecture"). Researchers realized:
- Pure **Word-level** tokenization leads to massive memory usage and frequent `<UNK>` errors.
- Pure **Character-level** tokenization makes sequences 5x-10x longer, destroying the model's ability to track long-range context.

### Pros & Limitations Table

| Strategy | Vocab Size | Sequence Length | Out-Of-Vocabulary (OOV) Handling |
| :--- | :--- | :--- | :--- |
| **Word-Level** | Enormous (500,000+) | Short | Poor (Replaces unknown words with `<UNK>`) |
| **Character-Level** | Very Small (~100-250) | Extremely Long | Excellent (No unknown characters) |
| **Byte-Level** | Fixed (256 bytes) | Long | Perfect (Represents any UTF-8 string) |
| **Subword-Level** | Optimal (~30,000-50,000) | Moderate | Excellent (Splits unknown words into known subparts) |

---

## 6. Practical Examples

1. **Example 1 (Word-level)**:
   - Text: `"I love AI"` → Tokens: `["I", "love", "AI"]` → IDs: `[12, 450, 99]`.
2. **Example 2 (Character-level)**:
   - Text: `"AI"` → Tokens: `["A", "I"]` → IDs: `[65, 73]`.
3. **Example 3 (Handling Unknown Words)**:
   - Word: `"unbelievably"` in Word-level (Vocab doesn't have it) → ID: `[1]` (`<UNK>`). Loss of meaning!
4. **Example 4 (Punctuation Tokenization)**:
   - Text: `"Hello, world!"` → Tokens: `["Hello", ",", "world", "!"]`.
5. **Example 5 (Byte-level UTF-8 representation)**:
   - Emoji `"😊"` → Byte IDs: `[240, 159, 152, 138]`.

---

## 7. Python Demonstration

Run this code in [code/day1_basic_tokenizers.py](file:///Users/sanketbisne/my-ai-course/code/day1_basic_tokenizers.py):

```python
import re

class SimpleWordTokenizer:
    def __init__(self, unk_token="<UNK>"):
        self.unk_token = unk_token
        self.vocab = {unk_token: 0}
        self.inv_vocab = {0: unk_token}

    def build_vocab(self, corpus):
        tokens = re.findall(r'\w+|[^\w\s]', corpus.lower())
        for token in tokens:
            if token not in self.vocab:
                token_id = len(self.vocab)
                self.vocab[token] = token_id
                self.inv_vocab[token_id] = token

    def encode(self, text):
        tokens = re.findall(r'\w+|[^\w\s]', text.lower())
        return [self.vocab.get(t, self.vocab[self.unk_token]) for t in tokens]

# Code explanation:
# Line 4: Initialize custom tokenizer with an unknown word placeholder.
# Line 9: Use regex to cleanly separate words and punctuation marks.
# Line 16: Look up IDs or fallback to index 0 (<UNK>) if word is not in vocab.
```

**Expected Output**:
```
Input Sentence: 'Transformers process AI language!'
Encoded Token IDs: [2, 3, 1, 4, 11]
Decoded Output: 'transformers process <UNK> language !'
```

---

## 8. Mini Project: Custom Dictionary Tokenizer
Your goal: Open [code/day1_basic_tokenizers.py](file:///Users/sanketbisne/my-ai-course/code/day1_basic_tokenizers.py) and execute it to see how your own dictionary tokenizer handles known vs unknown words!

---

## 9. Practice Questions

1. **Multiple-Choice**: What happens when a word-level tokenizer sees a word not in its training dictionary?
   - A) It crashes the computer
   - B) It skips the word
   - C) It converts it to an Out-Of-Vocabulary (`<UNK>`) token
   - D) It automatically invents a new word
2. **True/False**: Character-level tokenization produces shorter sequence lengths than word-level tokenization.
3. **Short-Answer**: Why is a fixed byte-level vocabulary size always 256?
4. **Conceptual**: If a model has a context window of 2,024 tokens, which tokenization method allows you to feed more total text: Word-level or Character-level?

---

## 10. Answers
1. **C** - It replaces unknown words with an `<UNK>` token because the ID matrix has no entry for it.
2. **False** - Character-level tokenization breaks words into individual letters, making sequence lengths much *longer*.
3. **Answer**: Because a standard computer byte contains 8 bits, yielding exactly $2^8 = 256$ possible values (0 to 255).
4. **Answer**: Word-level allows feeding more text because 2,024 word tokens represent ~2,000 full words, whereas 2,024 character tokens represent only ~400 short words!

---

## 11. Interview Questions

### Beginner
- **Q**: What is the purpose of tokenization in LLMs?
- **A**: Tokenization is the preprocessing step that converts raw human text into discrete numerical identifiers that can be processed by vector embedding layers.

### Intermediate
- **Q**: What is the Out-Of-Vocabulary (OOV) problem, and how do modern LLMs solve it?
- **A**: The OOV problem occurs when a model encounters words missing from its vocabulary dictionary. Modern LLMs solve this using **subword tokenization** (like BPE or SentencePiece), which breaks unknown words down into smaller sub-units or raw bytes.

---

## 12. Common Mistakes
- **Mistake 1**: Thinking 1 token always equals 1 word. (In reality, 100 words is typically around 130 tokens!).
- **Mistake 2**: Forgetting that spaces and punctuation marks are often treated as distinct tokens.

---

## 13. Cheat Sheet
- **Token**: The basic atomic unit of text for an AI model.
- **Vocabulary**: The lookup dictionary mapping token strings to integers.
- **OOV (`<UNK>`)**: Unknown word fallback marker.
- **Tradeoff**: Word-level = Short sequences, massive vocab. Char-level = Long sequences, tiny vocab. Subwords = Best of both worlds!

---

## 14. Revision: What Should I Remember?
- *"Computers don't read words—they lookup numbers in a token dictionary!"*
