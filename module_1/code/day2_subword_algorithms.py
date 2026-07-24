"""
Day 2: Advanced Subword Tokenization Algorithms (BPE, WordPiece, SentencePiece)
-------------------------------------------------------------------------------
This script demonstrates:
1. Byte Pair Encoding (BPE) from scratch (Frequency count, merging pair).
2. Hugging Face Pretrained BPE/WordPiece/SentencePiece inspection.
3. Mini Project: Train a BPE Tokenizer on custom text and segment novel words.
"""

from collections import defaultdict, Counter
import re

# ==========================================
# 1. BPE IMPLEMENTATION FROM SCRATCH
# ==========================================
class BPEFromScratch:
    def __init__(self, num_merges=10):
        self.num_merges = num_merges
        self.merges = {}
        self.vocab = set()
        
    def _get_stats(self, vocab_freqs):
        pairs = defaultdict(int)
        for word, freq in vocab_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[symbols[i], symbols[i+1]] += freq
        return pairs

    def _merge_vocab(self, pair, vocab_freqs):
        v_out = {}
        bigram = re.escape(' '.join(pair))
        p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        merged_pair = ''.join(pair)
        for word in vocab_freqs:
            w_out = p.sub(merged_pair, word)
            v_out[w_out] = vocab_freqs[word]
        return v_out

    def train(self, corpus):
        # 1. Initialize words with end-of-word indicator '#' or space splitting
        raw_words = re.findall(r'\w+', corpus.lower())
        vocab_freqs = Counter([' '.join(list(w)) + ' </w>' for w in raw_words])
        
        print(f"Initial Vocabulary Frequencies:\n{dict(vocab_freqs)}")
        
        for i in range(self.num_merges):
            pairs = self._get_stats(vocab_freqs)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            self.merges[best_pair] = ''.join(best_pair)
            vocab_freqs = self._merge_vocab(best_pair, vocab_freqs)
            print(f"Merge step {i+1}: {best_pair} -> {''.join(best_pair)} (Count: {pairs[best_pair]})")
            
        print("\nFinal Merged Vocabulary Sample:")
        for w, f in list(vocab_freqs.items())[:5]:
            print(f"  {w}: {f}")

print("="*60)
print("[1] BPE ALGORITHM FROM SCRATCH DEMONSTRATION")
print("="*60)
bpe = BPEFromScratch(num_merges=6)
sample_corpus = "hug hug hug hug hug hug hug hug Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging Hugging"
bpe.train(sample_corpus)

# ==========================================
# 2. HUGGING FACE PRETRAINED TOKENIZERS (BPE vs WordPiece vs SentencePiece)
# ==========================================
print("\n" + "="*60)
print("[2] HUGGING FACE TOKENIZERS COMPARISON")
print("="*60)

try:
    from transformers import AutoTokenizer

    print("\nLoading Tokenizers (GPT-2 for BPE, BERT for WordPiece, XLNet/T5 for SentencePiece)...")
    
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    test_word = "unbelievably"
    test_text = "Transformers tokenize text using subword algorithms like BPE and WordPiece."
    
    print(f"\nTest Text: '{test_text}'")
    print(f"GPT-2 (BPE) Tokens:       {gpt2_tok.tokenize(test_text)}")
    print(f"BERT (WordPiece) Tokens:  {bert_tok.tokenize(test_text)}")
    
    print(f"\nSubword breakdown for unknown word '{test_word}':")
    print(f"GPT-2 (BPE):              {gpt2_tok.tokenize(test_word)}")
    print(f"BERT (WordPiece):         {bert_tok.tokenize(test_word)} (Notice '##' prefix for non-initial subwords!)")

except Exception as e:
    print(f"\nNote: Hugging Face transformers check skipped or offline fallback active. Error: {e}")
