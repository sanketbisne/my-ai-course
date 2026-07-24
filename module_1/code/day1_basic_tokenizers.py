"""
Day 1: Basic Tokenization Strategies & Taxonomy
------------------------------------------------
This script demonstrates:
1. Word-Level Tokenization
2. Character-Level Tokenization
3. Byte-Level Tokenization
4. Mini Project: Custom Regex Dictionary Tokenizer with OOV Handling
"""

import re

# Sample input text for testing
sample_text = "Transformers are amazing! They power modern AI like ChatGPT."

print("="*60)
print(f"INPUT TEXT: '{sample_text}'")
print("="*60)

# ==========================================
# 1. WORD-LEVEL TOKENIZATION
# ==========================================
def word_tokenize(text):
    # Basic split by whitespace and punctuation using regex
    tokens = re.findall(r'\w+|[^\w\s]', text)
    return tokens

word_tokens = word_tokenize(sample_text)
print("\n[1] WORD-LEVEL TOKENIZATION:")
print(f"Tokens ({len(word_tokens)}): {word_tokens}")

# ==========================================
# 2. CHARACTER-LEVEL TOKENIZATION
# ==========================================
def char_tokenize(text):
    return list(text)

char_tokens = char_tokenize(sample_text)
print("\n[2] CHARACTER-LEVEL TOKENIZATION:")
print(f"Tokens ({len(char_tokens)}): {char_tokens[:20]} ... (truncated)")

# ==========================================
# 3. BYTE-LEVEL TOKENIZATION
# ==========================================
def byte_tokenize(text):
    # Convert string to UTF-8 bytes
    raw_bytes = text.encode('utf-8')
    return list(raw_bytes)

byte_tokens = byte_tokenize(sample_text)
print("\n[3] BYTE-LEVEL TOKENIZATION:")
print(f"Byte Integers ({len(byte_tokens)}): {byte_tokens[:20]} ... (truncated)")

# ==========================================
# 4. MINI PROJECT: CUSTOM DICTIONARY TOKENIZER
# ==========================================
class SimpleTokenizer:
    def __init__(self, pad_token="<PAD>", unk_token="<UNK>"):
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.vocab = {pad_token: 0, unk_token: 1}
        self.inv_vocab = {0: pad_token, 1: unk_token}
        
    def fit_on_text(self, corpus):
        # Build vocabulary from corpus
        tokens = re.findall(r'\w+|[^\w\s]', corpus.lower())
        for token in tokens:
            if token not in self.vocab:
                token_id = len(self.vocab)
                self.vocab[token] = token_id
                self.inv_vocab[token_id] = token
                
    def encode(self, text):
        tokens = re.findall(r'\w+|[^\w\s]', text.lower())
        ids = [self.vocab.get(token, self.vocab[self.unk_token]) for token in tokens]
        return ids
        
    def decode(self, ids):
        tokens = [self.inv_vocab.get(idx, self.unk_token) for idx in ids]
        return " ".join(tokens)

print("\n[4] MINI PROJECT: Custom Dictionary Tokenizer Demonstration")
training_corpus = "Transformers process language step by step. Language models are fun!"
tokenizer = SimpleTokenizer()
tokenizer.fit_on_text(training_corpus)

print(f"Vocabulary Size: {len(tokenizer.vocab)}")
print(f"Vocabulary: {tokenizer.vocab}")

test_sentence = "Transformers process AI language!"
encoded_ids = tokenizer.encode(test_sentence)
decoded_text = tokenizer.decode(encoded_ids)

print(f"\nTest Sentence: '{test_sentence}'")
print(f"Encoded Token IDs: {encoded_ids}")
print(f"Decoded Output:    '{decoded_text}' (Notice '<UNK>' for unknown word 'ai'!)")
