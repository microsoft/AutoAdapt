# Fine-Tuning and Retrieval Knowledge Base (SFT‑Focused)

## 1. Choosing Between SFT, DPO, and RAG

Modern LLM adaptation typically follows three distinct paradigms: **Supervised Fine-Tuning (SFT)**, **Direct Preference Optimization (DPO)**, and **Retrieval-Augmented Generation (RAG)**. Each solves a different class of problems, and choosing correctly is often more important than hyperparameter tuning.

### Supervised Fine-Tuning (SFT)
SFT trains the model to imitate high-quality reference outputs given prompts. It is the **default choice** when you have:
- High-quality instruction–response pairs
- A need to teach *new behaviors* or *formats*
- Domain adaptation (e.g., legal, medical, coding style)

SFT directly shifts the model’s behavior but risks **overfitting or forgetting** if data quality is low or training is excessive.

### Direct Preference Optimization (DPO)
DPO is used **after or instead of SFT** when you have **preference data** rather than gold answers. Instead of learning “what to say,” the model learns **what is better than what**.

Use DPO when:
- You have pairwise preferences (chosen vs rejected)
- You want better alignment, safety, or style
- You want to avoid RLHF complexity

DPO keeps the base model largely intact while reshaping its decision boundaries.

### Retrieval-Augmented Generation (RAG)
RAG **does not change model weights**. Instead, it augments the prompt with retrieved context at inference time.

Use RAG when:
- Knowledge changes frequently
- You need factual grounding or citations
- Fine-tuning is too expensive or risky

### Decision Rule (Practical Heuristic)
- **New behavior or format → SFT**
- **Preference or alignment tuning → DPO**
- **New or dynamic knowledge → RAG**
- **Stable behavior + dynamic facts → SFT/DPO + RAG**

---

## 2. Supervised Fine-Tuning (SFT) and DPO Hyperparameters

> The following hyperparameters apply to **SFT** and largely carry over to **DPO**, unless noted otherwise.

### Learning Rate
The learning rate (LR) controls the step size in weight updates during training and is the most critical hyperparameter in fine-tuning LLMs.

- **Typical Range:**  
  5e-6 to 2e-4

- **Recommended Values:**  
  - LoRA / QLoRA SFT: ~1e-4 (common default)  
  - Full fine-tuning: 1e-5 to 5e-5  
  - If unstable: reduce to ~3e-5  

- **Scheduling and Warmup:**  
  - Warmup: 5–10% of total steps  
  - Schedulers: linear decay or cosine decay  
  - Optimizer: AdamW is standard  

- **Task Considerations:**  
  - Generative instruction-following prefers lower LR  
  - LoRA tolerates higher LR due to fewer trainable params  

Learning rate heuristics remain identical for **DPO**, though DPO is often slightly more sensitive to instability.

---

### Number of Epochs
Epochs define how many times the model sees the full dataset.

- **Recommended:**  
  - Most SFT: 1–3 epochs  
  - Diminishing returns beyond ~3 epochs  

- **Monitoring:**  
  - Save checkpoints after each epoch  
  - Stop when validation quality stagnates or degrades  

- **Dataset Size Effects:**  
  - Small datasets: fewer epochs unless heavily regularized  
  - Very large datasets: often 1 epoch is sufficient  

These guidelines apply equally to **DPO**, with the added caution that over-training can exaggerate preference bias.

---

### Batch Size and Gradient Accumulation
Batch size affects training stability and throughput.

- **Effective Batch Size:**  
  - Recommended: start at ~16  
  - Up to ~32 if memory allows  

- **Practical Strategy:**  
  - Small micro-batch (1–4)  
  - Increase gradient accumulation to compensate  

- **Trade-offs:**  
  - Larger batches → smoother gradients  
  - Too small → noisy training  
  - Extremely large → worse generalization  

Batch sizing rules apply identically to **SFT and DPO**.

---

### DPO-Specific Hyperparameter: Beta (β)

**β (beta)** controls how strongly the model prefers the chosen response over the rejected one.

- **Role:**  
  - Scales the preference loss  
  - Higher β → stronger preference enforcement  

- **Typical Range:**  
  - 0.05 to 0.5  

- **Practical Guidance:**  
  - Start with β ≈ 0.1  
  - Increase if preferences are weakly enforced  
  - Decrease if outputs become overly rigid or brittle  

β is the **only fundamentally new hyperparameter** introduced by DPO relative to SFT.

---

## 3. Parameter-Efficient Fine-Tuning (PEFT)

> PEFT configurations are **orthogonal** to SFT/DPO hyperparameters and are kept separate.

### LoRA (Low-Rank Adaptation)

LoRA freezes base model weights and learns low-rank updates, dramatically reducing memory and compute requirements.

**Core LoRA Parameters:**
- **Rank (r):**  
  - Common: 8 or 16  
  - Higher r → more capacity, more memory  

- **Scaling (α):**  
  - Common default: 16  
  - Often kept constant  

- **Target Modules:**  
  - Minimal: `q_proj`, `v_proj`  
  - Maximal: all attention + MLP projections  

- **Dropout:**  
  - Usually 0  
  - Optional: 0.05–0.1 for small datasets  

LoRA works equally well for **SFT and DPO**.

---

## 4. Retrieval-Augmented Generation (RAG) Hyperparameters

RAG introduces a **retrieval system** rather than modifying training dynamics. Its effectiveness depends primarily on three choices.

### Embedding Model
Determines how documents and queries are represented.

**Selection Criteria:**
- Semantic alignment with domain
- Same embedding space for query + documents
- Strong performance on retrieval benchmarks

**Rule of Thumb:**  
Use the best general-purpose embedding model that fits your latency and cost constraints.

---

### Top-k (Number of Retrieved Chunks)
Controls how many documents are injected into the prompt.

- **Typical Values:**  
  - 3–5 for focused QA  
  - 5–10 for broader context  

- **Trade-off:**  
  - Too low → missing information  
  - Too high → noise, context dilution  

Choose the smallest `top_k` that reliably surfaces relevant information.

---

### Base Model (Generator)
The LLM used to generate the final answer from retrieved context.

**Guidance:**
- Larger models reason better over noisy retrieval
- Smaller models benefit from cleaner, lower `top_k`
- Instruction-tuned models work best for RAG

RAG performance is often bottlenecked by **retrieval quality**, not model size.