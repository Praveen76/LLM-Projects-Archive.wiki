# Q1. Explain Transformer architecture in steps.
Ans: The Transformer architecture is a deep learning model that has revolutionized natural language processing (NLP) tasks. It was introduced in the paper "Attention Is All You Need" by Vaswani et al. in 2017. The architecture is known for its parallelization and ability to capture long-range dependencies in sequences. Here are the steps to explain the Transformer architecture:

![TransformerArchitecture](https://github.com/Praveen76/LLM-Projects-Archive/blob/main/IMG_0063.webp)


**1. Input Representation:**
   - The input sequence, such as a sentence, is tokenized into smaller units, often words or subwords. Each token is then represented as an embedding vector using word embeddings.
  
**2. Positional Encodings:**
   - Positional encodings are added to the word embeddings to provide information about the position of each token in the sequence. This helps the model understand the order of words, as the basic Transformer architecture does not inherently capture positional information.

**3. Encoder Layers:**
   - The below steps are repeated in multiple encoder layers. Each encoder layer independently processes the input sequence and captures different aspects of the relationships between tokens.

     - **Multi-Head Self-Attention Mechanism:** The core of the Transformer model is the Multi-Head Self-Attention Mechanism. In this step, the model computes attention scores for each token in the sequence, allowing it to focus on different parts of the input sequence. It involves linear projections for Query (Q), Key (K), and Value (V) vectors, parallel processing across attention heads, and a concatenation and linear transformation step.

     - **Addition of Residual Connections and Layer Normalization:** Residual connections (skip connections) are added around each sub-layer (including the Multi-Head Self-Attention Mechanism), facilitating the flow of information through the network. Layer Normalization is applied independently to each dimension of the input after each sub-layer.

     - **Position-wise Feed-Forward Networks:** After the attention mechanism, the model employs Position-wise Feed-Forward Networks. These networks process the information captured by the attention mechanism in a position-specific manner. They involve two linear transformations with a ReLU activation in between.

     - **Addition of Residual Connections and Layer Normalization:**  
        - The normalization step helps stabilize the training process by ensuring that the inputs to each layer have a consistent scale, which aids in faster convergence during training.
        - Residual connections facilitate the flow of information through the network, mitigating the vanishing gradient problem. This allows for more effective training of deep networks.

**4. Decoder Layers:**
   - The decoder layers mirror the encoder layers but include an additional Encoder-Decoder Attention layer. The attention mechanism in the decoder is masked to prevent attending to future tokens.

**5. Final Linear and Softmax Layer (For Classification or Generation):**
   - The final output of the Transformer model passes through a linear layer, followed by a softmax activation function. This is used for classification tasks or to generate a probability distribution over the vocabulary for generation tasks.

The Transformer architecture has become the foundation for numerous state-of-the-art models in NLP, including BERT, GPT, and many others, and it has been extended to various applications beyond NLP, demonstrating its versatility and effectiveness in sequence modeling and understanding.

