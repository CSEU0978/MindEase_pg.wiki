## Functions:
1. **Softmax:**
   - The final activation function in the output layer of a neural network for multi-class classification problems. Allows the model to **assign probabilities to each class** and **makes predictions by selecting the class with the highest probability.**

1. **grad:**
2. **vmap:**
3. **XLA:**


## Neural Networks and Libraries:
1) **BERT:**           
   > _Bidirectional Encoder Representations from Transformer_  
   > Is a type of **DNN** (Directional Neural Network).
   - Relies on **self-attention mechanisms** to process sequential data
   - Captures context from both directions instead of just Right-to-Left or Left-to-Right
   - In pretraining, BERT learns to predict missing words(_Masked Tokens_) to determine if 2 sentences follow each other in the original text
     - This allows capturing of intricate relationships and relevant context
   - Can be fine-tuned after pre-training for specific tasks like NLP, text classification, named entity recognition, question answering, etc.
   - Works by using **MLM**(_Masked Language Modelling_) and **NSP**(_Next Sentence Prediction_) tasks on unlabelled data.

2) **JAX:**
   >_Just Another 'X' -> Successor to Autograd (library for auto differentiation)  
   > Is a **OSL** (Open Source Library)
   - Combines the ease of use of NumPy with the ability to leverage hardware acceleration for high-performance numerical computing
   - NumPy-like interface, easier to use and integrate existing libraries and codebases
   - Auto Differentiation support allows users to **compute gradients of functions, perform backpropagation for training DLMs**(Directional Language Models), etc. 
     - Helps optimize & update model parameters during training.
   - **Composable Function Transformers** provide ***JIT*** (just in time) compilations, ***vmap*** (auto-vectorization) and ***grad*** (auto-differentiation) to optimize performance and enable parallel execution.
   - **XLA integration** (Accelerated Linear Algebra) compiler translates numerical computations into efficient machine code for hardware acceleration.
   - Interoperable with **Tensorflow** and **PyTorch** libraries

3) **Tensorflow:**
     > Open Source Machine Learning Framework
   - Computational Graph represents functions and math operations as Nodes (_Tensors_) and Edges (_Flow_)
     - Represents the flow of data between operations 
     - Allows efficient computations and optimization of the calculations
   - Has Auto Differentiation - allows us to calculate the gradients of functions
   - **Flexible Model Architecture** - low level API (***TensorFlow Core***) and high level API (***Keras***)
     - Low-level API -> Allows control over model construction and training
     - High-level API -> Provides an intuitive interface for rapid model development
   - **Distributed Computing Capability** allows model training across multiple machines
   - Integrates 3rd' party libraries and tools for use

