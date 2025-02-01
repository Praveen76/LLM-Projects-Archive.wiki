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

