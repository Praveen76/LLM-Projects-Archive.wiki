# Q1: Explain Llama2 Architecture.

### Transformer Framework
Llama 2 is built upon the transformer architecture, a milestone in NLP that supports parallelized data processing. Rather than handling text strictly in a sequential fashion, transformers employ self-attention to capture global relationships across an entire sequence simultaneously. This parallelism speeds up both training and inference, making the framework ideal for large-scale tasks. Llama 2 adopts this proven design while incorporating new optimizations to boost efficiency and scalability.

![Llama2 Architecture](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/LlamaArch.png)

Image Credit: [Umar Jamil](https://www.youtube.com/watch?v=Mn_9W1nCFLo&t=3451s)


# **Positional Embedding in Llama 2**

In Transformer models, **positional embeddings** are essential for providing the model with information about the order of words in a sentence. This helps the model understand how the meaning of a word is influenced by its position relative to other words. Llama 2 introduces a novel approach called **Rotary Position Embedding (RoPE)**, which represents positional information in the **angular domain** rather than assigning fixed positional weights.


### **Rotary Position Embedding (RoPE)**

RoPE encodes positional information by **rotating the hidden-state embeddings** at specific angles, where the rotation angle is proportional to the word’s position in the sequence. Instead of directly adding positional values, RoPE applies a transformation that introduces angular shifts within the embedding space.

![Figure 3: Visualization of Rotary Position Embedding](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/Rotary%20Position%20Embedding.png)


The **relationship between two embeddings** is governed by the cosine of the angular difference between them:

```math
\text{Correlation} \propto \cos(\theta_2 - \theta_1)
```

Where:
- $\( \theta_1 \)$ and $\( \theta_2 \)$ represent the rotation angles corresponding to the positions of two different words.
- The **smaller the difference** between $\( \theta_1 \)$ and $\( \theta_2 \)$, the **stronger the correlation** between the words.

This mechanism ensures that words that are closer together in a sentence exhibit higher similarity, effectively capturing **relative positional relationships**. RoPE’s angular representation makes it especially effective in handling long sequences while maintaining contextual coherence.


### Grouped Query Attention (GQA)
A key innovation in Llama 2 is Grouped Query Attention (GQA). Traditional attention methods evaluate attention scores between every query and token, which can become computationally heavy as sequence length increases. GQA addresses this by grouping queries, thereby cutting down on the number of required calculations while preserving accuracy. This approach significantly lowers memory usage and accelerates processing, making Llama 2 well-suited for tasks dealing with long contexts—such as text summarization or extensive document generation. By refining how attention is computed, GQA achieves a balance between speed and performance.

### Rotary Positional Embeddings (RoPE)
To understand the order of tokens within a sequence, Llama 2 uses Rotary Positional Embeddings (RoPE). Instead of assigning each token a fixed position, RoPE encodes relative positions through rotational transformations. This design choice grants the model more flexibility in handling sequences of various lengths, enhancing its grasp of context over extended passages. Consequently, Llama 2 maintains coherence in tasks that depend on sustained attention—like long-form storytelling or comprehensive technical writing.

### Root Mean Square Layer Normalization (RMSNorm)
Llama 2 employs Root Mean Square Layer Normalization (RMSNorm) to stabilize training and improve convergence rates. Whereas traditional layer normalization calculates mean and variance—which can be computationally demanding—RMSNorm normalizes inputs using their root mean square values. This optimization helps the model train more efficiently while upholding solid performance across diverse NLP tasks.


# Q2: How Generative Models can produce different outputs on each run?
Answer:

**Deep neural networks** can be viewed as mathematical functions where inputs and parameters determine a single, consistent output. This implies that for a fixed input, the output will always remain the same. However, generative models often produce different outputs on each run—something made possible by **samplers**. 

## Samplers in LLMs

Samplers add variability to LLM outputs. We’ll discuss how **greedy selection** differs from more advanced sampling methods and cover the components and parameters that control these samplers.


### Greedy Selection

![Greedy Selection of Logits](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/GreedySelectionFromLogits.png)

Image Credit: [Medium Post](https://medium.com/@utsavtiwari9936/introduction-to-llama2-part-2-samplers-bd1e637ca4b9)

A model’s final linear layer (LM Head) produces *logits*, whose dimension equals the vocabulary size( number of tokens in language dictionary). Each logit represents the relative likelihood of each token in vocab  to be the next token ( in Next token prediction task). Under greedy selection, we typically apply a softmax to these logits, then pick the highest-probability token using an `argmax` operation. This process will always select the same token for a given input, resulting in **identical outputs** each time. Even without softmax, the token with the largest logit is invariably chosen, so **greedy decoding** is deterministic.

### Sampler

To generate more varied outputs, we introduce a **sampler** that uses multiple operations: **Temperature**, **TopK**, **TopP**, and **RandomPick**. These components diversify the tokens that can appear at each step, thereby generating more creative text.

![Sampler](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/Sampler.png)

Image Credit: [Medium Post](https://medium.com/@utsavtiwari9936/introduction-to-llama2-part-2-samplers-bd1e637ca4b9)

#### Temperature
Before applying softmax, we scale the logits by dividing them by the **Temperature** parameter:
```
Scaled-Logits = Logits / Temperature
```
1. **Temperature < 1**: Magnifies logits, making certain probabilities stand out more. This leads to more *deterministic* outputs.
2. **Temperature > 1**: Compresses logits, evening out their probabilities. The model then has a higher chance of picking from less probable tokens, resulting in *more diverse* outputs.


#### TopK
With **TopK**, we sort logits in descending order and keep only the top K, ignoring the rest. For instance, if `K=5`, only the five highest-probability tokens remain. This filters out less likely tokens while still leaving multiple possibilities for the model to choose from.



![Probability bar graph of logits post top K](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/ProbabilityBarGraph.png)

Image Credit: [Medium Post](https://medium.com/@utsavtiwari9936/introduction-to-llama2-part-2-samplers-bd1e637ca4b9)

For example, if K=5 then a possible list of {index, prob.} pair can be [{0,0.15}, {2,0.2}, {3,0.15}, {4,0.1}, {6,0.1}]

#### TopP
Also known as *nucleus sampling*, **TopP** considers tokens in descending order of probability, accumulating their probabilities until reaching a threshold `P`. Only tokens within that cumulative probability mass are retained. For example, if `P=0.5`, the sampler will include tokens until their combined probability sums to 0.5, discarding any that would exceed this total.

![Cumulative Probability bar graph of logits post top P](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/CumulativeProbBarGraph.png)

Image Credit: [Medium Post](https://medium.com/@utsavtiwari9936/introduction-to-llama2-part-2-samplers-bd1e637ca4b9)

For example, if we assume for the above example given P=0.5, then the TopP filter will only pass the leading three indexes which are [ {2,0.2}, {0,0.15}, {3,0.15}], since the sum of all three probabilities:

0.2 + 0.15 + 0.15 = 0.5, which is ≤P(0.5)
#### RandomPick
Finally, **RandomPick** chooses the next token randomly from the set that passed through TopP (and TopK, if applied). This can be a uniform random draw or weighted according to each token’s probability distribution.


### Temperature–TopP Interaction
Because **TopP** depends on each token’s probability, how temperature adjusts those probabilities affects the number of tokens that survive the TopP filter. A **higher temperature (>1)** produces more uniform probabilities, allowing a wider range of tokens to pass the threshold. Conversely, a **lower temperature (<1)** amplifies the differences in probabilities, meaning fewer tokens cross the TopP boundary—thus leading to less varied outputs.

### Conclusion
In summary, **samplers** are what let an LLM produce multiple, diverse responses. By adjusting parameters like temperature, TopK, and TopP, you can shift a model’s style from strictly deterministic (greedy selection) to highly creative (random sampling). These techniques empower LLMs to generate richer, more engaging text for a variety of applications.

# Q2.1: Can you explain the significance of passing logits to softmax in above answer?
Answer:

# **Understanding the Role of Softmax in Transforming Logits**

The **softmax function** is used to convert raw scores, known as **logits**, into **probabilities** that sum to 1. This is crucial in language models because it allows us to interpret each score as the likelihood of selecting a specific token.

## **Mathematical Formula of Softmax**

For a vector of logits \([z_1, z_2, ..., z_n]\), the softmax function computes the probability for the \(i^{th}\) token as:

```math
P_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}
```

Where:
- \( z_i \) is the logit for the \( i^{th} \) token.
- The numerator exponentiates the logit \( z_i \) to ensure positivity.
- The denominator normalizes the values so that the total sum equals 1, making them valid probabilities.


## **Example: Applying Softmax to Logits**

Let’s consider a simple example where a language model outputs the following logits for three tokens:

```python
Logits = [2.0, 1.0, 0.1]
```

### **Step 1: Exponentiate the Logits**

We apply the exponential function to each logit:

```math
e^{2.0} = 7.389, \quad e^{1.0} = 2.718, \quad e^{0.1} = 1.105
```

### **Step 2: Compute the Sum of Exponentials**

```math
7.389 + 2.718 + 1.105 = 11.212
```

### **Step 3: Calculate the Probabilities**

Now, divide each exponentiated value by the total sum:

```math
P(\text{Token 1}) = \frac{7.389}{11.212} \approx 0.659
```

```math
P(\text{Token 2}) = \frac{2.718}{11.212} \approx 0.242
```

```math
P(\text{Token 3}) = \frac{1.105}{11.212} \approx 0.099
```

So, after applying softmax, we get the **probabilities:**

```python
Probabilities = [0.659, 0.242, 0.099]
```

## **Key Insights**

1. **Logit Magnitude Affects Probability:**  
   The higher the logit, the larger its corresponding probability after softmax. In this case, the first logit (2.0) dominates with ~66% probability.

2. **Exponentiation Amplifies Differences:**  
   Small differences between logits get amplified. For example, although the gap between 2.0 and 1.0 is just 1, it results in a much larger probability gap (0.659 vs. 0.242).

3. **Probabilities Sum to 1:**  
   This normalization ensures we can interpret the outputs as a valid probability distribution for sampling the next token.

## **Softmax in the Context of Samplers**

- **Greedy Decoding:** Selects the token with the highest probability after softmax (in this case, Token 1).
- **Random Sampling:** Randomly selects a token based on the probabilities. Even though Token 1 is the most likely, Tokens 2 and 3 still have a chance of being chosen.


## **Bonus: Effect of Temperature on Softmax**

The **temperature** parameter modifies the logits before applying softmax:

```math
P_i = \frac{e^{z_i / T}}{\sum_{j=1}^{n} e^{z_j / T}}
```

- **Lower Temperature (\(T < 1\))** sharpens the distribution, making high logits even more dominant (reducing randomness).
- **Higher Temperature (\(T > 1\))** flattens the distribution, increasing the chances for lower-logit tokens to be selected (adding more randomness).

