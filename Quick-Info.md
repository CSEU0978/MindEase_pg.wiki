## Glossary:
1. **Softmax:** (Function)
   - The final activation function in the output layer of a neural network for multi-class classification problems. Allows the model to **assign probabilities to each class** and **makes predictions by selecting the class with the highest probability.**  

1. **grad:** (Function)
2. **vmap:**
3. **XLA:**
4. **Pathways:** (ML system/algorithm)
5. **Attention Layers:**
6. **Feedforward Layer:**

7. **Few-Shot Learning:** (Function)
   - A specific application of Transfer learning   
   - A meta-learning function, where the learner is trained on several related tasks during the meta-training phase to be able to generalize unseen related tasks with few examples during the meta-testing phase.
     - Aims to learn a classifier to recognize unseen classes during training based on limited examples.
   - Alternative to **Zero-Shot** Learning where there are *no explicit examples* available
     - Useful when there is a lack of unlabeled data for specific tasks or to adapt a pre-trained model.

8. **ZeRO:** (Function)

9. **Activation Memory Optimization :** (Function)
10. **Gradient Accumulation :** (Function)
11. **W++ :**
    - A machine-readable character-prompt format (used in the character description box). Allows us to type more in the prompt without using too many tokens.
    - Alternatively use _BooStyle_ -> check r/PygmalionAi >> u/MuricanPie
12. ** :** 
13. ** :** 
14. ** :** 
15. ** :** 
16. ** :** 
17. ** :** 
18. ** :** 

## Neural Networks and Libraries:
1) **BERT:**           
   > _Bidirectional Encoder Representations from Transformer_  
   > Is a type of **DNN** (Directional Neural Network).  
   > Pretrained Language Model for NLP tasks
   - Relies on **self-attention mechanisms** to process sequential data
   - Captures context from both directions instead of just Right-to-Left or Left-to-Right
   - In pretraining, BERT learns to predict missing words(_Masked Tokens_) to determine if 2 sentences follow each other in the original text
     - This allows capturing of intricate relationships and relevant context
   - Can be fine-tuned after pre-training for specific tasks like NLP, text classification, named entity recognition, question answering, etc.
   - Works by using **MLM**(_Masked Language Modelling_) and **NSP**(_Next Sentence Prediction_) tasks on unlabelled data.

2) **JAX:**
   >_Just Another 'X' -> Successor to Autograd (library for auto differentiation)  
   > Is a **OSL** (Open Source Library)  
   > Numerical Computing Library with Auto Differentiation (***grad***) capabilities
   - Combines the ease of use of NumPy with the ability to leverage hardware acceleration for high-performance numerical computing
   - NumPy-like interface, easier to use and integrate existing libraries and codebases
   - Auto Differentiation support allows users to **compute gradients of functions, perform backpropagation for training DLMs**(Directional Language Models), etc. 
     - Helps optimize & update model parameters during training.
   - **Composable Function Transformers** provide ***JIT*** (just in time) compilations, ***vmap*** (auto-vectorization) and ***grad*** (auto-differentiation) to optimize performance and enable parallel execution.
   - **XLA integration** (Accelerated Linear Algebra) compiler translates numerical computations into efficient machine code for hardware acceleration.
   - Interoperable with **Tensorflow** and **PyTorch** libraries

3) **Tensorflow:**
   > Open Source Machine Learning Framework  
   > Versatile Machine Learning Framework with ***grad***, dist training & deployment and server capabilities
   - Computational Graph represents functions and math operations as Nodes (_Tensors_) and Edges (_Flow_)
     - Represents the flow of data between operations 
     - Allows efficient computations and optimization of the calculations
   - Has Auto Differentiation - allows us to calculate the gradients of functions
   - **Flexible Model Architecture** - low level API (***TensorFlow Core***) and high level API (***Keras***)
     - Low-level API -> Allows control over model construction and training
     - High-level API -> Provides an intuitive interface for rapid model development
   - **Distributed Computing Capability** allows model training across multiple machines
   - Integrates 3rd' party libraries and tools for use

4) **PaLM:**
   > Pathways Language Model
   > Is a type of **LLM** (Large Language Model).
   - Is a **540B parameter, densely activated** Transformer Language Model.
   - Uses ***Pathways*** ( a new ML system) which enables high-efficiency training across multiple TPU(Tensor Processing Unit) pods.
     - Training is scaled using Data-parallelism
   - Reformulated Transformer Block allows for **Attention** and **Feedforward layers** to be computed in parallel, enabling speedups from TPU compiler optimizations.
   - "Lossless" vocabulary preserves whitespace (for code), splits out-of-vocab unicode chars into bytes, and splits numbers into individual tokens for each digit. 


5) **DeepSpeed:**
   > Open Source Library that accelerates DeepLearning Training
   - Provides **Model Parallelism**, which distributes model parameters over multiple devices.
   - ***ZeRO*** (_Zero Redundancy Optimizer_) optimizations and *reduces memory consumption* during training by **partitioning and optimizing the model** & **optimizer states** across devices 
   - ***Activation Memory Optimization*** reduces memory footprint by using **intermediate activation functions** enabling the training of deeper and wider models with limited GPU memory.
   - Provides ***Gradient Accumulation*** for use cases where batch sizes are limited by memory constraints.
   - Allows **Auto Loss Scaling** which dynamically adjusts the loss scale _to prevent_ underflow or overflow situations during optimization.
   - Provides efficient training pipelines which overlap computation and communication to reduce training time. 
   - Integration with PyTorch

6) **Perceptron: **
   > Single Layer Neural Network
   - Binary Linear Classifier
   - Consists of:
     - 1) Input Values or One Input Layer
     - 2) (Coded/Calculated) Weights and Biases(shifts values positively or negatively)
     - 3) Net Sum -> (input x weights)<sub>1</sub> + (input x weights)<sub>2</sub> + ... + (input x weights)<sub>n</sub>
     - 4) **Activation Function** (Threshold Function which only activates if conditions are met hence, **binary**) 

