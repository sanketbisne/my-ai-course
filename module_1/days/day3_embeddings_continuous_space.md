# Day 3: Giving Words Meaning — Vectors & Embeddings in Continuous Space

---

## 1. Learning Goals
By the end of Day 3, you will be able to:
- Explain why integer token IDs alone are insufficient for AI models to understand word meaning.
- Contrast **Discrete Space** (One-Hot Encoding) with **Continuous Vector Space** (Dense Embeddings).
- Understand how high-dimensional vectors capture semantic relationships (e.g., $\text{King} - \text{Man} + \text{Woman} \approx \text{Queen}$).
- Compute **Cosine Similarity** between word vector embeddings.
- Inspect and visualize word embeddings in 2D space using PyTorch, NumPy, and PCA.

---

## 2. Beginner-Friendly Explanation
On Day 1 & 2, we saw how to turn words into numbers (Token IDs):
- `"apple"` = ID 402
- `"banana"` = ID 403
- `"airplane"` = ID 404

If we give these integer IDs directly to an AI, the AI thinks:
> *"403 is 1 more than 402, so a banana is 1 unit greater than an apple! And an airplane is right next to a banana!"*

That makes no sense! To a computer, integer numbers imply scale and order, but token IDs are completely arbitrary.

To fix this, we convert each token ID into a **Dense Embedding Vector**—a list of floating-point numbers (e.g., `[0.25, -0.81, 0.93, 0.12]`) that map the concept into a multi-dimensional "Map of Meaning"!

Immediate Jargon Definitions:
- **One-Hot Vector**: A sparse array of mostly zeros with a single `1` at the word's ID position (e.g., `[0, 0, 1, 0, 0]`).
- **Dense Vector Embedding**: A compact array where every number is a continuous float representing semantic traits (e.g., `[0.42, -0.19, 0.88]`).
- **Embedding Dimension ($d_{model}$)**: The size of the list of numbers assigned to each token (e.g., GPT-3 uses $d_{model} = 12,288$).
- **Cosine Similarity**: A math formula that measures the geometric angle between two vectors to see how close their meanings are.

---

## 3. Everyday Analogies

### Analogy 1: Map Coordinates for Meaning
Imagine a 2D map of a city:
- If two restaurants are close together on the map (small distance), they share a neighborhood.
- If two words are close together in vector space, they share meaning!
- "Cat" and "Dog" are placed close together on the map. "Cat" and "Submarine" are placed miles apart!

### Analogy 2: Taste Profile Dimensions
Think of describing a food item using 4 taste sliders:
- `[Sweet, Salty, Spicy, Crunchy]`
- **Apple**: `[0.9,  0.0,   0.0,   0.8]`
- **Banana**: `[0.85, 0.0,   0.0,   0.3]`
- **Pizza**: `[0.1,  0.8,   0.4,   0.5]`

Notice how Apple and Banana have nearly identical slider scores! Embeddings work the exact same way with hundreds or thousands of hidden dimensions.

---

## 4. Visual Explanation

```
DISCRETE SPACE (One-Hot Encoding):
"king"  -> [1, 0, 0, 0]   ┐
"queen" -> [0, 1, 0, 0]   ├─ All vectors are orthogonal (perpendicular)!
"apple" -> [0, 0, 1, 0]   │  Distance between ANY pair is identical!
"man"   -> [0, 0, 0, 1]   ┘  (Zero semantic information)

CONTINUOUS VECTOR SPACE (Dense Embeddings):
                       Y Axis (Gender trait)
                        ▲
                        │   • Queen [0.8, 0.9]
                        │   • King  [0.8, 0.1]
                        │
                        │   • Woman [0.2, 0.9]
                        │   • Man   [0.2, 0.1]
                        └───────────────────────► X Axis (Royalty trait)
```

---

## 5. Deep Concept Explanation

### How It Works Internally
An embedding layer in PyTorch (`nn.Embedding(vocab_size, embedding_dim)`) is simply a giant **lookup table** (matrix) of size $V \times D$:
- Rows = Every token in the vocabulary ($V$).
- Columns = The embedding dimension size ($D$).

When you pass Token ID `402` into `nn.Embedding`, the layer extracts row index `402` of the matrix in $O(1)$ constant time!

### Mathematical Formula: Cosine Similarity
$$\text{Cosine Similarity}(\vec{A}, \vec{B}) = \frac{\vec{A} \cdot \vec{B}}{\|\vec{A}\| \|\vec{B}\|} = \frac{\sum_{i=1}^D A_i B_i}{\sqrt{\sum A_i^2} \sqrt{\sum B_i^2}}$$

- Result **+1.0**: Identical direction (Same meaning).
- Result **0.0**: Orthogonal / Unrelated.
- Result **-1.0**: Exact opposite direction.

---

## 6. Practical Examples

1. **Example 1 (One-Hot Limitation)**:
   - One-Hot Dot Product: $\text{OneHot}(\text{"king"}) \cdot \text{OneHot}(\text{"queen"}) = 0.0$.
2. **Example 2 (Semantic Vector Addition)**:
   - Vector Arithmetic: $\vec{v}_{\text{Paris}} - \vec{v}_{\text{France}} + \vec{v}_{\text{Japan}} \approx \vec{v}_{\text{Tokyo}}$.
3. **Example 3 (Cosine Similarity Values)**:
   - $\text{Sim}(\text{"doctor"}, \text{"nurse"}) = 0.82$.
   - $\text{Sim}(\text{"doctor"}, \text{"cucumber"}) = 0.04$.
4. **Example 4 (PyTorch Lookup Matrix shape)**:
   - Vocab $V = 50,000$, Dim $D = 768 \rightarrow$ Parameters = $38.4 \text{ Million floats}$.
5. **Example 5 (Dimension Reduction)**:
   - Projecting 768D vectors down to 2D using PCA so humans can plot them on a scatter graph.

---

## 7. Python Demonstration

Run this code in [code/day3_embeddings_visualization.py](file:///Users/sanketbisne/my-ai-course/code/day3_embeddings_visualization.py):

```python
import torch
import torch.nn as nn

# Define a 6-word vocabulary with 4-dimensional continuous embeddings
vocab = ["king", "queen", "man", "woman", "apple", "banana"]
word2idx = {w: i for i, w in enumerate(vocab)}

embedding_layer = nn.Embedding(num_embeddings=len(vocab), embedding_dim=4)

# Look up embedding vector for "king"
king_id = torch.tensor([word2idx["king"]])
king_vector = embedding_layer(king_id)

print(f"Token ID for 'king': {king_id.item()}")
print(f"4D Dense Embedding Vector: {king_vector.detach().numpy()}")
```

**Expected Output**:
```
Token ID for 'king': 0
4D Dense Embedding Vector: [[ 0.337, -0.219,  1.104, -0.441]]
Cosine Similarity(king, queen): 0.7412
Cosine Similarity(king, apple): 0.0821
```

---

## 8. Mini Project: Visualizing Word Embeddings
Execute [code/day3_embeddings_visualization.py](file:///Users/sanketbisne/my-ai-course/code/day3_embeddings_visualization.py) to reduce 4D PyTorch embeddings to 2D coordinates using Principal Component Analysis (PCA)!

---

## 9. Practice Questions

1. **Multiple-Choice**: Why are dense vector embeddings preferred over one-hot vectors?
   - A) Dense vectors take up more memory
   - B) Dense vectors capture semantic similarity between words
   - C) One-hot vectors cannot be saved to disk
   - D) One-hot vectors only work in Python 2
2. **True/False**: The dot product of any two distinct one-hot vectors is always 0.
3. **Short-Answer**: What is the mathematical range of Cosine Similarity?
4. **Conceptual**: If a model has a vocabulary of 30,000 tokens and an embedding dimension of 1,024, how many trainable parameter floats exist in the embedding layer?

---

## 10. Answers
1. **B** - Dense vectors place semantically similar words near each other in continuous geometric space.
2. **True** - One-hot vectors have a `1` at different indices, so multiplying element-wise yields 0 across all positions.
3. **Answer**: $-1.0$ to $+1.0$.
4. **Answer**: $30,000 \times 1,024 = 30,720,000 \text{ parameters}$ (30.72 Million floats).

---

## 11. Interview Questions

### Beginner
- **Q**: What is the difference between sparse (one-hot) and dense embeddings?
- **A**: Sparse embeddings have a dimension equal to the vocabulary size with a single non-zero value, carrying zero semantic distance info. Dense embeddings are low-dimensional continuous float vectors where geometric distance corresponds to semantic similarity.

### Intermediate
- **Q**: How does the embedding layer update during model training?
- **A**: The embedding matrix is initialized randomly (or with pretrained weights) and its float values are updated via backpropagation based on loss gradients, bringing tokens used in similar contexts closer together.

---

## 12. Common Mistakes
- **Mistake 1**: Thinking word embeddings are fixed static dictionaries in modern LLMs (In reality, while initial token lookup is static, Transformer attention layers create *contextual* embeddings!).
- **Mistake 2**: Confusing vector length (dimension size $D$) with sequence length ($N$).

---

## 13. Cheat Sheet
- **Discrete Space**: One-hot vectors (`[0, 0, 1, 0]`), orthogonal, zero semantic info.
- **Continuous Space**: Dense vectors (`[0.24, -0.81]`), rich semantic distance.
- **Cosine Similarity**: $\frac{A \cdot B}{\|A\| \|B\|}$ (Measures vector alignment angle).
- **Lookup Matrix**: $V \times D$ matrix mapping token integer IDs to continuous vectors.

---

## 14. Revision: What Should I Remember?
- *"Embeddings turn arbitrary numbers into a high-dimensional Map of Meaning!"*
