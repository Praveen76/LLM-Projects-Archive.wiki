**Q1: Explain Llama2 Architecture.**

### Transformer Framework
Llama 2 is built upon the transformer architecture, a milestone in NLP that supports parallelized data processing. Rather than handling text strictly in a sequential fashion, transformers employ self-attention to capture global relationships across an entire sequence simultaneously. This parallelism speeds up both training and inference, making the framework ideal for large-scale tasks. Llama 2 adopts this proven design while incorporating new optimizations to boost efficiency and scalability.

![Llama2 Architecture](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/LlamaArch.png)

Image Credit: [Umar Jamil](https://www.youtube.com/watch?v=Mn_9W1nCFLo&t=3451s)

### Grouped Query Attention (GQA)
A key innovation in Llama 2 is Grouped Query Attention (GQA). Traditional attention methods evaluate attention scores between every query and token, which can become computationally heavy as sequence length increases. GQA addresses this by grouping queries, thereby cutting down on the number of required calculations while preserving accuracy. This approach significantly lowers memory usage and accelerates processing, making Llama 2 well-suited for tasks dealing with long contexts—such as text summarization or extensive document generation. By refining how attention is computed, GQA achieves a balance between speed and performance.

### Rotary Positional Embeddings (RoPE)
To understand the order of tokens within a sequence, Llama 2 uses Rotary Positional Embeddings (RoPE). Instead of assigning each token a fixed position, RoPE encodes relative positions through rotational transformations. This design choice grants the model more flexibility in handling sequences of various lengths, enhancing its grasp of context over extended passages. Consequently, Llama 2 maintains coherence in tasks that depend on sustained attention—like long-form storytelling or comprehensive technical writing.

### Root Mean Square Layer Normalization (RMSNorm)
Llama 2 employs Root Mean Square Layer Normalization (RMSNorm) to stabilize training and improve convergence rates. Whereas traditional layer normalization calculates mean and variance—which can be computationally demanding—RMSNorm normalizes inputs using their root mean square values. This optimization helps the model train more efficiently while upholding solid performance across diverse NLP tasks.


**Q2: How Generative Models can produce different outputs on each run?**
Answer:

Below is a rephrased version of the content, preserving the core ideas but avoiding direct copy-paste language:

---

**Deep neural networks** can be viewed as mathematical functions where inputs and parameters determine a single, consistent output. This implies that for a fixed input, the output will always remain the same. However, generative models often produce different outputs on each run—something made possible by **samplers**. This write-up explores the role of samplers in Large Language Models (LLMs) and how they enable creative, diverse text generation.

---

## Samplers in LLMs

Samplers add variability to LLM outputs. We’ll discuss how **greedy selection** differs from more advanced sampling methods and cover the components and parameters that control these samplers.

---

### Greedy Selection

![Greedy Selection of Logits](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/GreedySelectionFromLogits.png)
Image Credit: [Medium Post](https://medium.com/@utsavtiwari9936/introduction-to-llama2-part-2-samplers-bd1e637ca4b9)
*(Figure 1: Greedy selection from logits always yields the same token for a given input)*

A model’s final linear layer (LM Head) produces *logits*, whose dimension equals the vocabulary size. Each logit represents the relative likelihood of a token. Under greedy selection, we typically apply a softmax to these logits, then pick the highest-probability token using an `argmax` operation. This process will always select the same token for a given input, resulting in **identical outputs** each time. Even without softmax, the token with the largest logit is invariably chosen, so **greedy decoding** is deterministic.

---

### Sampler

To generate more varied outputs, we introduce a **sampler** that uses multiple operations: **Temperature**, **TopK**, **TopP**, and **RandomPick**. These components diversify the tokens that can appear at each step, thereby generating more creative text.

![Sampler](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/Sampler.png)
Image Credit: [Medium Post](https://medium.com/@utsavtiwari9936/introduction-to-llama2-part-2-samplers-bd1e637ca4b9)
*(Figure 2: High-level diagram of sampler workflow, including Temperature, TopK, TopP, and RandomPick)*
---

#### Temperature
Before applying softmax, we scale the logits by dividing them by the **Temperature** parameter:
```
Scaled-Logits = Logits / Temperature
```
1. **Temperature < 1**: Magnifies logits, making certain probabilities stand out more. This leads to more *deterministic* outputs.
2. **Temperature > 1**: Compresses logits, evening out their probabilities. The model then has a higher chance of picking from less probable tokens, resulting in *more diverse* outputs.

---

#### TopK
With **TopK**, we sort logits in descending order and keep only the top K, ignoring the rest. For instance, if `K=5`, only the five highest-probability tokens remain. This filters out less likely tokens while still leaving multiple possibilities for the model to choose from.

![Probability bar graph of logits post top K](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/ProbabilityBarGraph.png)
Image Credit: [Medium Post](https://medium.com/@utsavtiwari9936/introduction-to-llama2-part-2-samplers-bd1e637ca4b9)
---

#### TopP
Also known as *nucleus sampling*, **TopP** considers tokens in descending order of probability, accumulating their probabilities until reaching a threshold `P`. Only tokens within that cumulative probability mass are retained. For example, if `P=0.5`, the sampler will include tokens until their combined probability sums to 0.5, discarding any that would exceed this total.

![Cumulative Probability bar graph of logits post top P](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/CumulativeProbBarGraph.png)
Image Credit: [Medium Post](https://medium.com/@utsavtiwari9936/introduction-to-llama2-part-2-samplers-bd1e637ca4b9)
---

#### RandomPick
Finally, **RandomPick** chooses the next token randomly from the set that passed through TopP (and TopK, if applied). This can be a uniform random draw or weighted according to each token’s probability distribution.

---

### Temperature–TopP Interaction
Because **TopP** depends on each token’s probability, how temperature adjusts those probabilities affects the number of tokens that survive the TopP filter. A **higher temperature (>1)** produces more uniform probabilities, allowing a wider range of tokens to pass the threshold. Conversely, a **lower temperature (<1)** amplifies the differences in probabilities, meaning fewer tokens cross the TopP boundary—thus leading to less varied outputs.

---

### Conclusion
In summary, **samplers** are what let an LLM produce multiple, diverse responses. By adjusting parameters like temperature, TopK, and TopP, you can shift a model’s style from strictly deterministic (greedy selection) to highly creative (random sampling). These techniques empower LLMs to generate richer, more engaging text for a variety of applications.

