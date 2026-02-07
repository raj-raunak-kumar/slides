# TokenSmiths SLM: From Python Logic to React UI

---

## Slide 1: Title Slide

# TokenSmiths SLM
### The Architecture of a Small Language Model
**Bridging Python Logic & Interactive UI**

*   **Goal**: Understand the system by tracing the data flow from Python algorithms to React visualizations.
*   **Core Concept**: A hybrid intelligence combining statistical speed (N-Grams) with deep learning understanding (Transformer).

---

## Slide 2: The Core Pipeline

### End-to-End Architecture

```mermaid
graph LR
    A[Input Text] --> B[Tokenizer]
    B --> C{Hybrid Brain}
    
    subgraph "Hybrid Brain (Python/JS)"
        C1[N-Gram Model] 
        C2[Transformer Model]
        C1 --"P(Next | History)"--> M[Mixer]
        C2 --"P(Next | Context)"--> M
    end
    
    M --"Combined Probs"--> D[Sampling Strategy]
    D --"Top-P / Temp"--> E[Raw Output]
    E --> F{Ollama Refinement?}
    F --"Yes"--> G[Llama 3.2 Polish]
    F --"No"--> H[Final Text]
    G --> H
```

**The Data Journey:**
1.  **Raw Input**: We start with a string (e.g., "The soul").
2.  **Integer IDs**: The **Tokenizer** converts words to numbers.
3.  **Parallel Thinking**:
    *   **N-Gram**: Looks at the exact phrase "The soul" in the database.
    *   **Transformer**: Understands the *idea* of a "soul" mathematically.
4.  **Consensus**: The **Mixer** (controlled by the slider) blends these two opinions.
5.  **Selection**: **Sampler** picks the next word based on probability & creativity settings.
6.  **Refinement**: Optionally, a larger brain (**Ollama**) rewrites the result into a masterpiece.

---

## Slide 3: High-Level Architecture

### The Digital Brain

The system is split into two distinct phases:

1.  **The Architect (Python)**:
    *   **Role**: Design, Training, and Export.
    *   **Output**: `marcus-model.json` (The trained weights and vocabulary).
2.  **The Actor (React + JS)**:
    *   **Role**: Inference and Visualization.
    *   **Action**: Loads the JSON and "acts out" the model's thinking process in the browser.

---

## Slide 4: Data Management - The Three Personas

### 1. Three Minds, Three Worlds

*   **Concept**: We don't train just one generic model. We train **three separate specialist brains**, each on a unique dataset.
*   **The Datasets**:
    1.  **Marcus Aurelius** (`data.txt`): *Meditations*. Style: Stoic, philosophical, calm.
    2.  **Batman** (`batman.txt`): *Arkham Archives*. Style: Gritty, detective, dark.
    3.  **Isaac Newton** (`newton.txt`): *Principia*. Style: Formal, scientific, precise.
*   **Training Process**:
    The system runs the training pipeline three distinct times (see `train_all.sh`):
```bash
# 1. Train Marcus
node build-model.js data.txt marcus-model.json

# 2. Train Batman
node build-model.js batman_style_slm_training.txt batman-model.json

# 3. Train Newton
node build-model.js newton_method_formal_dataset.txt newton-model.json
```
*   **Result**: Three completely different `JSON` files. When you switch the dropdown in the UI, you are hot-swapping the entire brain (Vocabulary + Weights).

---

## Slide 5: Step 1 - The Tokenizer (Building the Dictionary)

### Standardizing Language

*   **Concept**: Machines don't understand words; they understand numbers. We must build a fixed list of known words (Vocabulary).
*   **Python Logic**:
```python
class Tokenizer:
    def fit(self, text):
        # 1. Normalize: lowercase, remove special chars
        text = text.lower()
        tokens = re.sub(r"[^\\w\\s']", ' ', text).split()
        
        # 2. Count & Filter: Keep top 2000 frequent words
        counts = Counter(tokens)
        self.vocab = [word for word, count in counts.most_common(2000)]
        
        # 3. Map: Create lookups (Word -> ID, ID -> Word)
        self.word2idx = {word: i for i, word in enumerate(self.vocab)}
```
*   **Analogy**: The "dictionary" allows everyone to agree that "Apple" is word #452.
*   **UI Mapping**: The **Persona Dropdown** selects which "dictionary" (Marcus, Batman, Newton) we load.

---

## Slide 6: Step 2 - Embedding Layer (Words to Numbers)

### Meaning in Mathematics

*   **Concept**: Converting a discrete ID (e.g., #452) into a vector of numbers that represents its *meaning*.
*   **Python Logic**:
```python
class TinyTransformer(nn.Module):
    def __init__(self, config):
        # Create a lookup table: 2000 words -> 64 dimensions each
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)

    def forward(self, x):
        # Look up the vector for each token ID
        x = self.embedding(x)  # Shape: [Batch, Time, 64]
        return x
```
*   **Analogy**: "King" isn't just a word; it's `[Royal: 0.9, Male: 0.9, Age: 0.5]`.
*   **UI Mapping**: This happens invisibly, but it's the foundation for the **Attention Map** colors later.

---

## Slide 7: Step 3 - Positional Encoding (Order Matters)

### Knowing "When" things happen

*   **Concept**: A Transformer processes all words at once (parallel). It needs help to know that "Man bites Dog" is different from "Dog bites Man".
*   **Python Logic**:
```python
# Create a learnable vector for every position (1st, 2nd, 3rd word...)
self.pos_embedding = nn.Parameter(torch.randn(config.context_size, config.d_model))

def forward(self, x):
    # Add position info to word meaning
    tok_emb = self.embedding(x)
    pos_emb = self.pos_embedding[:T, :]
    
    x = tok_emb + pos_emb # Meaning + Position
    return x
```
*   **Analogy**: Adding page numbers to a loose stack of papers so you can read them in order.
*   **UI Mapping**: Implicit in the text generation order in the **Output Box**.

---

## Slide 8: Step 4 - The N-Gram Model (Statistical Memory)

### The "Muscle Memory"

*   **Concept**: "What usually comes next?" Pure counting, no understanding.
*   **Python Logic**:
```python
class NGramModel:
    def get_probs(self, history):
        # Check 4-gram history ("The soul becomes")
        if history in self.counts[4]:
            return self.counts[4][history] / total
            
        # Fallback to 3-gram ("soul becomes")
        elif history[-2:] in self.counts[3]:
            return self.counts[3][history[-2:]] / total
```
*   **Analogy**: Autocomplete on your phone. It remembers you usually type "Morning" after "Good".
*   **UI Mapping**: Controlled by the **Mixing Weight Slider** (Left side = N-Gram).

---

## Slide 9: Step 5 - Self-Attention (The Core)

### The "Golden Search"

*   **Concept**: The model looks at all previous words to decide which ones are relevant to the current prediction.
*   **Python Logic**:
```python
class MultiHeadAttention(nn.Module):
    def forward(self, x):
        # Query (What I'm looking for), Key (What I define myself as)
        q = self.q_proj(x)
        k = self.k_proj(x)
        
        # Calculate relevance scores
        wei = q @ k.transpose(-2, -1) 
        wei = F.softmax(wei, dim=-1) # Normalize to 0-1
        
        # Apply attention to Values (Information)
        v = self.v_proj(x)
        out = wei @ v
        return out, wei # Return output AND attention weights
```
*   **Analogy**: A detective connecting clues on a pinboard.
*   **UI Mapping**: The **Attention Heatmap**. Bright squares = High `wei` values.

---

## Slide 10: Step 6 - Attention Masking (The Future is Hidden)

### No Cheating Allowed

*   **Concept**: When training, the model can see the whole sentence. We must hide the future words so it learns to *predict* them, not just *read* them.
*   **Python Logic**:
```python
# Create a lower-triangular matrix of 1s
tril = torch.tril(torch.ones(T, T))

# Set future positions to -infinity (probability 0)
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=-1)
```
*   **Analogy**: Taking a test with a piece of paper covering the answers below the current question.
*   **UI Mapping**: The **Attention Map** is always a triangle (or only shows past tokens interactions).

---

## Slide 11: Step 7 - Feed-Forward Network (Thinking)

### Processing the Insights

*   **Concept**: After gathering information via Attention, the model "thinks" about it to form a conclusion.
*   **Python Logic**:
```python
class FeedForward(nn.Module):
    def __init__(self, config):
        self.net = nn.Sequential(
            # Expand to 4x size to process complex features
            nn.Linear(config.d_model, 4 * config.d_model),
            nn.ReLU(), # Activation function (Non-linearity)
            # Project back to normal size
            nn.Linear(4 * config.d_model, config.d_model)
        )
```
*   **Analogy**: You gathered the clues (Attention); now you sit down and deduce the culprit (FeedForward).
*   **UI Mapping**: Invisible calculation that improves the quality of the selected word.

---

## Slide 12: Step 8 - The Training Loop

### Learning from Experience

*   **Concept**: How the model gets smart. It makes a guess, checks the real answer, and adjusts its brain (weights).
*   **Python Logic**:
```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(epochs):
    logits, _ = model(inputs) # Guess
    loss = F.cross_entropy(logits, targets) # Check error
    
    loss.backward() # Calculate blame (gradients)
    optimizer.step() # Update weights to fix error
```
*   **Analogy**: Trying to shoot a basketball. You miss left (Loss), so next time you aim slightly right (Update).
*   **UI Mapping**: The **"Start Training"** button and the **Loss Chart** (The line going down means error is decreasing).

---

## Slide 13: Step 9 - Hybrid Inference (The Decision)

### The Council of Two

*   **Concept**: Merging the statistical N-Gram with the neural Transformer.
*   **Python Logic**:
```python
def hybrid_predict(model, ngram_model, mixing_weight):
    # 1. Get Transformer Probabilities
    probs_trans = F.softmax(model(input_ids), dim=-1)
    
    # 2. Get N-Gram Probabilities
    probs_ngram = ngram_model.get_probs(history)
    
    # 3. Mix: Linear Interpolation
    final_probs = (mixing_weight * probs_trans) + 
                  ((1 - mixing_weight) * probs_ngram)
    return final_probs
```
*   **Analogy**: Asking both a Historian (N-Gram) and a Visionary (Transformer) for advice, and weighing their input.
*   **UI Mapping**: **Mixing Weight Slider**.

---

## Slide 14: Step 10 - Sampling (Top-P & Temperature)

### Controlling Creativity

*   **Concept**: We have probabilities (e.g., "is": 40%, "becomes": 30%, "eats": 1%). How do we pick one?
*   **Python Logic**:
```python
# Temperature: Flatten or sharpen distribution
logits = logits / temperature 

# Top-P (Nucleus Sampling): Cut off the long tail of bad options
sorted_probs, _ = torch.sort(probs, descending=True)
cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
# Remove tokens where cumulative probability > top_p
probs[cumulative_probs > top_p] = 0 
```
*   **Analogy**:
    *   **Temperature**: High = Wild guessing. Low = Safe, boring answers.
    *   **Top-P**: Only considering the "Top 5 reasonable answers" and ignoring the nonsense.
*   **UI Mapping**: **Temperature** and **Top-P Sliders**.

---

## Slide 15: Step 11 - Ollama Integration (Post-Processing)

### The Editor-in-Chief

*   **Concept**: Using a Local LLM (Llama 3) to refine the output.
*   **Python Logic**:
```python
payload = {
    "model": "llama3.2",
    "prompt": f"Rewrite this as {persona}: '{raw_text}'"
}
response = requests.post("http://localhost:11434/api/generate", json=payload)
```
*   **Analogy**: A junior writer drafts the story, and a senior editor polishes the grammar and style.
*   **UI Mapping**: **Ollama Checkbox** and the **Terminal** output log.

---

## Slide 16: Step 12 - JS Implementation (The Browser's Brain)

### Running it Live

*   **Concept**: We cannot run Python in the browser easily. We re-implemented the math in JavaScript!
*   **JS Logic (`inference.js`)**:
```javascript
// JS version of the Python 'forward' function
runTransformer(tokens) {
    // Math manually implemented!
    const Q = matMul(X, Wq); 
    const K = matMul(X, Wk);
    const scores = dotProduct(Q, K) / Math.sqrt(d_model);
    const attention = softmax(scores);
    // ...
}
```
*   **Significance**: The UI is not just a video; it is actually performing the matrix multiplication math in real-time using the weights trained in Python.
*   **UI Mapping**: The entire **Generate** button functionality.

---

## Slide 17: Conclusion

### A Transparent System

*   **What we built**: A clear, "Glass Box" AI.
*   **Why**: To understand the magic.
*   **Summary**:
    1.  **Python** defines the rules and trains the brain.
    2.  **JSON** stores the knowledge.
    3.  **JavaScript** brings it to life in the browser.
    4.  **React** visualizes the hidden internal states (Attention).

*   **Takeaway**: AI is not magic; it is just Math (Matrix Multiplication + Probability) at scale.
