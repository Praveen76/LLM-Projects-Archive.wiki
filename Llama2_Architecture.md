# Q1: Explain Llama2 Architecture.

### Transformer Framework
Llama 2 is built upon the transformer architecture, a milestone in NLP that supports parallelized data processing. Rather than handling text strictly in a sequential fashion, transformers employ self-attention to capture global relationships across an entire sequence simultaneously. This parallelism speeds up both training and inference, making the framework ideal for large-scale tasks. Llama 2 adopts this proven design while incorporating new optimizations to boost efficiency and scalability.

![Llama2 Architecture](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/LlamaArch.png)

Image Credit: [Umar Jamil](https://www.youtube.com/watch?v=Mn_9W1nCFLo&t=3451s)

### Root Mean Square Layer Normalization (RMSNorm)
Llama 2 employs Root Mean Square Layer Normalization (RMSNorm) to stabilize training and improve convergence rates. Whereas traditional layer normalization calculates mean and variance—which can be computationally demanding—RMSNorm normalizes inputs using their root mean square values, providing implicit learning rate adaption. This optimization helps the model train more efficiently while upholding solid performance across diverse NLP tasks.

### Grouped Query Attention (GQA)
A key innovation in Llama 2 is Grouped Query Attention (GQA). Traditional attention methods evaluate attention scores between every query and key/token, which can become computationally heavy as sequence length increases. GQA addresses this by grouping queries, thereby cutting down on the number of required calculations while preserving accuracy. This approach significantly lowers memory usage and accelerates processing, making Llama 2 well-suited for tasks dealing with long contexts—such as text summarization or extensive document generation. By refining how attention is computed, GQA achieves a balance between speed and performance.

### **Rotary Position Embedding (RoPE)**

In Transformer models, **positional embeddings** are essential for providing the model with information about the order of words in a sentence. This helps the model understand how the meaning of a word is influenced by its position relative to other words. Llama 2 introduces a novel approach called **Rotary Position Embedding (RoPE)**, which represents positional information in the **angular domain** rather than assigning fixed positional weights.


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


**Rotary Position Embedding (RoPE)** stands out for its ability to integrate **relative positional information** directly into the self-attention mechanism. Unlike traditional approaches, RoPE introduces several key benefits:

### 🔑 **Key Advantages of RoPE:**

1. **Adaptability to Sequence Lengths:**  
   Traditional positional embeddings require setting a maximum sequence length, which limits their flexibility. RoPE, however, generates positional encodings dynamically, allowing it to handle sequences of varying lengths without predefined constraints.

2. **Natural Decay of Token Dependencies:**  
   RoPE models the relationships between tokens more intuitively. As the distance between tokens increases within a sequence, the model gradually reduces their inter-dependency. This **decaying effect** mirrors how humans process language, where the relevance of earlier words diminishes over time.

3. **Improved Self-Attention Mechanism:**  
   By incorporating **relative positional encoding** directly into the linear self-attention layers, RoPE enhances the model’s ability to capture contextual information. This is a significant improvement over traditional absolute positional embeddings, which lack this level of precision in representing token relationships.


### **Key-Value (KV) Caching**

**Key-Value (KV) caching** is an optimization technique designed to speed up inference, especially in **autoregressive models** like GPT and LLaMA. In these models, tokens are generated sequentially(one by one), which often leads to repetitive calculations at each step.

### 🚀 **How KV Caching Works:**

- Instead of recalculating the **Key (K)** and **Value (V)** matrices every time a new token is processed, KV caching stores these matrices from previous steps.
- This reduces redundant computations, leading to **faster matrix multiplications** and improved overall performance during inference.

![KV-Cache](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/KV-Cache.gif)

### ⚠️ **Trade-off:**  
While KV caching improves computational efficiency, it requires **additional GPU or CPU memory** to store the cached Key and Value states. This memory overhead is the primary trade-off for faster inference.



### **SwiGLU Activation Function**

**SwiGLU** (Swish-Gated Linear Unit) is an advanced activation function used in LLaMA 2 models to enhance the performance of the **feed-forward network (FFN)** layers within the Transformer architecture.

```python
def sigmoid(x, beta=1):
    return 1 / (1 + torch.exp(-x * beta))

def swiglu(x, beta=1):
    return x * sigmoid(x, beta)
```

![SwiGLU](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/images/SwiGLU.png)


#### 🌟 **Benefits of SwiGLU:**

1. **Smooth Optimization:**  
   SwiGLU is smoother compared to traditional functions like ReLU. This smoothness leads to **better optimization** and allows the model to **converge faster** during training.

2. **Capturing Complex Patterns:**  
   Unlike monotonic functions, SwiGLU is **non-monotonic**, enabling it to model more **complex, non-linear relationships** between inputs and outputs. This property enhances the model’s ability to learn intricate patterns from data


### Rotary Positional Embeddings (RoPE) in Llama 2 summary:
To understand the order of tokens within a sequence, Llama 2 uses Rotary Positional Embeddings (RoPE). Instead of assigning each token a fixed position, RoPE encodes relative positions through rotational transformations. This design choice grants the model more flexibility in handling sequences of various lengths, enhancing its grasp of context over extended passages. Consequently, Llama 2 maintains coherence in tasks that depend on sustained attention—like long-form storytelling or comprehensive technical writing.

# Q1.1 : What is Q, K and V in above explanation?
Answer: In the context of **self-attention** (used in Transformer models like Llama 2), terms like **query** and **token** are crucial to understanding how attention mechanisms work. Here’s a breakdown of what they mean:

### **1. What is a Token?**

A **token** is the basic unit of input text processed by a language model. It can represent:
- A word (in simple tokenization),
- A subword (like “play” and “ing” in “playing”),
- Or even individual characters, depending on the tokenizer used.

For example, the sentence:
```
"Machine learning is powerful."
```
Could be tokenized as:
```
["Machine", "learning", "is", "power", "ful", "."]
```

Each of these tokens is then converted into a vector representation (embedding) that captures its meaning in numerical form.

### **2. What is a Query (Q), Key (K), and Value (V)?**

In **self-attention**, each token’s embedding is projected into three different vectors:
- **Query (Q)**: Represents the current token’s intent—*what* it’s looking for in other tokens.
- **Key (K)**: Represents the content of each token—*what* information it has to offer.
- **Value (V)**: Holds the actual data that will be passed on to the next layer after attention scoring.

These vectors are generated by multiplying the token’s embedding with learned weight matrices:
```math
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
```
Where:
- \( X \) is the token embedding,
- \( W_Q, W_K, W_V \) are weight matrices for queries, keys, and values, respectively.


### **3. How Self-Attention Works: Query Meets Token**

The attention mechanism works by comparing each **query** to all **keys** (derived from tokens) to determine *how much attention* each token should receive.

The formula for computing attention scores is:
```math
\text{Attention Score} = \text{softmax}\left(\frac{Q \cdot K^T}{\sqrt{d_k}}\right)
```
- The **dot product** between a query and a key measures their similarity.
- The **softmax** function converts these scores into probabilities, which determine how much weight each token’s **value** will have in the final output.

This process is repeated for every token, allowing the model to understand relationships like:
- Which words are relevant to each other,
- Which words should influence the meaning of others (e.g., in long sentences or complex structures).

### **Summary:**

- A **token** is a unit of text processed by the model.
- A **query** is a vector representing *what* a token wants to focus on.
- In self-attention, each query compares itself with all tokens (through their keys) to compute attention scores.
- **GQA** reduces this computational load by grouping queries and sharing attention across them, improving efficiency.

# Q1.2: Can you explain Q, K and V and self attention mechanism mathematically?
Answer:
### **Example of Query (Q), Key (K), and Value (V) in Self-Attention**

Let’s walk through a simple example to understand how **Query (Q)**, **Key (K)**, and **Value (V)** work in self-attention. 


### **Step 1: Input Tokens**

Consider the simple sentence:

```
"Data is power"
```

After tokenization, we have three tokens:
```
[ "Data", "is", "power" ]
```

Each token is represented by an **embedding vector**. For simplicity, we'll assume 3-dimensional embeddings:

```plaintext
Data  → [1, 0, 1]
is    → [0, 1, 1]
power → [1, 1, 0]
```

These embeddings form the **input matrix \( X \)**:
```math
X = 
\begin{bmatrix}
1 & 0 & 1 \\ 
0 & 1 & 1 \\ 
1 & 1 & 0
\end{bmatrix}
```

### **Step 2: Linear Transformation to Q, K, V**

The model learns **weight matrices** to project the input into three new spaces:
- \( W_Q \) for **Query (Q)**
- \( W_K \) for **Key (K)**
- \( W_V \) for **Value (V)**

Let’s assume simple 3×3 weight matrices for demonstration:

```math
W_Q = 
\begin{bmatrix}
1 & 0 & 1 \\
0 & 1 & 0 \\
1 & 0 & 1
\end{bmatrix}, 
\quad
W_K = 
\begin{bmatrix}
0 & 1 & 1 \\
1 & 0 & 1 \\
1 & 1 & 0
\end{bmatrix}, 
\quad
W_V = 
\begin{bmatrix}
1 & 1 & 0 \\
0 & 1 & 1 \\
1 & 0 & 1
\end{bmatrix}
```

Now, we calculate \( Q, K, V \) using matrix multiplication:

```math
Q = X \cdot W_Q, \quad K = X \cdot W_K, \quad V = X \cdot W_V
```

### **Step 3: Calculating Q, K, V**

#### **Query (Q):**

```math
Q = 
\begin{bmatrix}
1 & 0 & 1 \\ 
0 & 1 & 1 \\ 
1 & 1 & 0
\end{bmatrix}
\cdot
\begin{bmatrix}
1 & 0 & 1 \\
0 & 1 & 0 \\
1 & 0 & 1
\end{bmatrix}
=
\begin{bmatrix}
2 & 0 & 2 \\
1 & 1 & 1 \\
1 & 1 & 1
\end{bmatrix}
```

#### **Key (K):**

```math
K = 
\begin{bmatrix}
1 & 0 & 1 \\ 
0 & 1 & 1 \\ 
1 & 1 & 0
\end{bmatrix}
\cdot
\begin{bmatrix}
0 & 1 & 1 \\
1 & 0 & 1 \\
1 & 1 & 0
\end{bmatrix}
=
\begin{bmatrix}
1 & 2 & 1 \\
2 & 1 & 1 \\
1 & 1 & 2
\end{bmatrix}
```

#### **Value (V):**

```math
V = 
\begin{bmatrix}
1 & 0 & 1 \\ 
0 & 1 & 1 \\ 
1 & 1 & 0
\end{bmatrix}
\cdot
\begin{bmatrix}
1 & 1 & 0 \\
0 & 1 & 1 \\
1 & 0 & 1
\end{bmatrix}
=
\begin{bmatrix}
2 & 1 & 1 \\
1 & 1 & 2 \\
1 & 2 & 0
\end{bmatrix}
```

### **Step 4: Calculating Attention Scores**

The **attention score** between tokens is computed using the **dot product** of queries and keys, followed by scaling and softmax:

```math
\text{Attention Scores} = \frac{Q \cdot K^T}{\sqrt{d_k}}
```
Where \( d_k \) is the dimension of the key vectors (in this case, 3).

##### **Dot Product (Q · Kᵀ):**

```math
Q \cdot K^T = 
\begin{bmatrix}
2 & 0 & 2 \\
1 & 1 & 1 \\
1 & 1 & 1
\end{bmatrix}
\cdot
\begin{bmatrix}
1 & 2 & 1 \\
2 & 1 & 1 \\
1 & 1 & 2
\end{bmatrix}^T
=
\begin{bmatrix}
4 & 6 & 6 \\
4 & 4 & 4 \\
4 & 4 & 4
\end{bmatrix}
```

##### **Scaling by \( \sqrt{3} \approx 1.732 \):**

```math
\text{Scaled Attention} = 
\begin{bmatrix}
2.31 & 3.46 & 3.46 \\
2.31 & 2.31 & 2.31 \\
2.31 & 2.31 & 2.31
\end{bmatrix}
```

##### **Applying Softmax (Row-wise):**

After applying softmax, the rows will sum to 1, producing probabilities that indicate **how much attention each token pays to the others**.

### **Step 5: Final Output Calculation**

The final output is obtained by multiplying the attention scores with the **Value (V)** matrix:

```math
\text{Output} = \text{Softmax}(Q \cdot K^T) \cdot V
```

This output will be passed to the next Transformer layer or used for token prediction.

### 🚀 **Key Takeaways:**

- **Query (Q):** Represents *what* each token is looking for in other tokens.
- **Key (K):** Represents *what* each token contains.
- **Value (V):** Holds the actual content that will be aggregated based on attention scores.

In **self-attention**, each token compares its query with every key to decide how much attention to pay, and the corresponding values are weighted accordingly to generate the output.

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
P_i = \frac{e^{z_j}}{\sum_{j=1}^{n} e^{z_j}}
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


# Question 2.2: Can you tell me how temperature can amplify or even out probabilities with the help of an example?
Ans:

## Example 1: A Three-Token Candidate Set

**Assume the raw (unscaled) logits for three tokens are:**

- **Token A:** 3.0  
- **Token B:** 1.0  
- **Token C:** 0.0  

### **Case 1A: High Temperature (T = 1.5)**

1. **Scale the logits:**  
   - A: 3.0 ÷ 1.5 = 2.0  
   - B: 1.0 ÷ 1.5 ≈ 0.67  
   - C: 0.0 ÷ 1.5 = 0.0  

2. **Apply the exponential (to get unnormalized probabilities):**  
   - A: exp(2.0) ≈ 7.39  
   - B: exp(0.67) ≈ 1.95  
   - C: exp(0.0) = 1.0  

3. **Compute the total sum:**  
   - Total ≈ 7.39 + 1.95 + 1.0 = 10.34

4. **Calculate softmax probabilities:**  
   - **P(A)** ≈ 7.39 ÷ 10.34 ≈ **0.715**  
   - **P(B)** ≈ 1.95 ÷ 10.34 ≈ **0.188**  
   - **P(C)** ≈ 1.0 ÷ 10.34 ≈ **0.097**

5. **Apply TopP (p = 0.8):**  
   - Sort tokens by probability: A (0.715), B (0.188), C (0.097).  
   - **Cumulative sum:**  
     - After A: 0.715 (still below 0.8)  
     - Adding B: 0.715 + 0.188 = 0.903 (now above 0.8)  
   - **Result:** Tokens A and B are retained.  
     
   *Interpretation:* At a higher temperature, the probabilities are “flatter,” so even though Token A is the best candidate, Token B still has enough probability to help push the cumulative sum past 0.8. This yields **more varied** choices.

---

### **Case 1B: Low Temperature (T = 0.5)**

1. **Scale the logits:**  
   - A: 3.0 ÷ 0.5 = 6.0  
   - B: 1.0 ÷ 0.5 = 2.0  
   - C: 0.0 ÷ 0.5 = 0.0  

2. **Apply the exponential:**  
   - A: exp(6.0) ≈ 403.43  
   - B: exp(2.0) ≈ 7.39  
   - C: exp(0.0) = 1.0  

3. **Compute the total sum:**  
   - Total ≈ 403.43 + 7.39 + 1.0 ≈ 411.82

4. **Calculate softmax probabilities:**  
   - **P(A)** ≈ 403.43 ÷ 411.82 ≈ **0.980**  
   - **P(B)** ≈ 7.39 ÷ 411.82 ≈ **0.018**  
   - **P(C)** ≈ 1.0 ÷ 411.82 ≈ **0.002**

5. **Apply TopP (p = 0.8):**  
   - Sorted order: A (0.980), then B (0.018), then C (0.002).  
   - **Cumulative sum:**  
     - Token A alone is already 0.980, which exceeds 0.8.
   - **Result:** **Only Token A is retained.**

   *Interpretation:* With a lower temperature, the top candidate (A) becomes extremely dominant. It already covers 98% of the probability mass, so additional tokens aren’t needed to reach the TopP threshold. This leads to **less varied** outputs.


