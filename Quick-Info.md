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

9. **Activation Memory Optimization:** (Function)
10. **Gradient Accumulation:** (Function)

11. **W++ :**
    - A machine-readable character-prompt format (used in the character description box). Allows us to type more in the prompt without using too many tokens.
    - Alternatively use _BooStyle_ -> check r/PygmalionAi >> u/MuricanPie

12. **Epoch:** (Hyperparameter)
    - Defines the number of times that the learning algorithm will work through the entire training dataset. 
      - One epoch means that each sample in the training dataset has had an opportunity to update the internal model parameters at least once. This is achieved by passing the entire dataset forward and backwards through the NN  only *once*.
        - **Single epochs** result in **underfitting**.
        - **Excessive epochs** may result in **overfitting**.
    - Epochs consist of one or more _**batches**_.

13. **Batch size:** (Hyperparameter)
    - Total Number of training examples present in a **SINGLE** batch. 
    - Number of samples processed before the model is updated.

14. **Iterations:** 
    - Number of ***batches*** need to complete 1 ***Epoch***.
      - eg: If a dataset has 2000 examples, A batch size of 500 will take 4 iterations to complete 1 Epoch.

15. **LoRA :** (Training Method)
    > Low Rank Adaptations of Large Language Models  
    > Parameter Efficient Fine Tuning (***PEFT***) 
    - Low Rank Adaptation decomposes the weight matrices of the pre-trained model into low-rank factors. This decomposition reduces the number of parameters for more efficient computation.
      - Adds pairs of rank-decomposition weight matrices (called update matrices) to existing weights, and only trains those newly added weights.
    - Focuses on modifying a subset of parameters which are **most relevant** to the task target rather than updating the entire model. 
      - Smaller subset adaptation = Faster adaptation times, lower memory requirements and more optimized computing.
16. **Prefix Tuning :** (Training Method)
    > Parameter Efficient Fine Tuning (***PEFT***)  
    - Prefix is a set of free parameters that are trained alongside the model.
    - Goal is to find context that steers the model towards generating text that solves a *specific* task.
    - Keeps Language model parameters frozen and modifies a sequence of continuous **task-specific vectors** which are attached to the beginning of the input, or prefix
      - Is also referred to as an *"additive method"* as it prepends to input.

17. **Safetensors :** (File Format)
    - A safe, fast file format for storing and loading tensors and tensor checkpoints.
    - Alternative to **.bin** files (*Pickled files*) 
    - Fast due to "Zero Copy"
    - Allows *"lazy-loading"* -> loading only part of the tensor in an efficient manner 
    - preferred over the Transformers library.

18. **.bin & "pickle" :** (File Format)
    - Typically, PyTorch model weights are saved or **"pickled"** into a **.bin** file with Python's "pickle" utility. 
      - Pickle is used to serialize and deserialize Python objects -> it converts the Python object into a binary format to be stored or transferred over the network. 
        - Since the file is in BINARY, the computer needs to compile the code in order to interpret it hence it is **DANGEROUS** as these **files may contain malicious software that can't be detected**.
      - Pickled files can be used for caching, data persistence and inter-process communications. 

19. **Quantization:** (ML system/Algorithm)
    - Reduces the *precision* or *bitwidth* of numerical data like weights, activations, and gradients in MLMs (Machine Learning Models).  
    - Reduces memory footprint and computational requirements of the model **without** significantly reducing accuracy.
    - Types of Quantization: 
      - a. **Weight**: Quantizes the weights of a Neural Network model. Reduces 32-bit fp (floating point) integers to 8-bit integers or lower for reduced memory usage and more efficient computation.
      - b. **Activation**: Quantizes intermediate activations of the Neural Network during inference which reduces the precision of the activation values to lower bitwidths.
      - c. **Quantization-Aware Training**: Training a model from scratch *knowing* it will be quantized later. During Training, specialized techniques and loss functions **encourage the model to learn robust representations (of the data) that are easy to quantize**.
      - d. **Post-Training Quantization:** Quantizing a pre-trained model without retraining.

20. **Transformer:** (ML system/Architecture)
    - A type of artificial neural network architecture that learn context and understanding through sequential data analysis.
    - Due to **positional embeddings** and **multihead attention**, transformers **allow for simultaneous sequence processing**, which means that model training can be **sped up through parallelization**.
    - Transformer models apply an evolving set of mathematical techniques, called **attention **or **self-attention**, to detect subtle ways even distant data elements in a series influence and depend on each other.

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

6) **Perceptron:**
   > Single Layer Neural Network
   - Binary Linear Classifier
   - Consists of:
     - 1) Input Values or One Input Layer
     - 2) (Coded/Calculated) Weights and Biases(shifts values positively or negatively)
     - 3) Net Sum -> (input x weights)<sub>1</sub> + (input x weights)<sub>2</sub> + ... + (input x weights)<sub>n</sub>
     - 4) **Activation Function** (Threshold Function which only activates if conditions are met hence, **binary**) 

7) **Policy Network:**
   > Type of Network used for Reinforcement Learning
   - A network which learns to give a **definite output** (fixed output) for a given (particular) input.
     - eg: Input a1 gives a state s1 (moving up) & Input a2 gives a state s2(going down) in the game. 
   - Is usually implemented with a *discount* factor (penalty function) to prevent the reward value from going to infinity. (Network always tries to maximize reward).

8) **PEFT:**
   > Parameter Efficient Fine-Tuning
   > Open Source Library supporting ***LoRA***s, ***Prefix Tuning***, ***P-Tuning*** and ***Prompt-Tuning***
   - PEFT essentially provides performance comparable to **Full Fine-Tuning** while only having a small number of parameters.
   - Different training methods have *subtle* differences however, they all freeze the pre-trained model weights and only update the subsets as needed.
     - Freezing the model weights and updating subsets **prevents** the occurrence of **"catastrophic forgetting"** where the model starts forgetting the first tasks learned in favour of learning the subsequent tasks.
   - Makes tiny checkpoints while training the model instead of large checkpoints which impact portability.
     - **Smaller checkpoints** allow **quicker deployment** of trained weights for multiple models without having to replace the entire model.
   - PEFTs are **less prone** to overfitting as the model is not extensively modified.
   - PEFTs have **Better Performance** in **out-of-domain** scenarios with low-data regimes. (*specifically when there is low data availability*) 
   - In in-context learning, the model is provided with a prompt and returns in-context updates of the tasks assigned. 
     - Processing a prompt each time the model makes a prediction takes time. PEFT is an *alternative to prompting* via *fine-tuning* small subsets of the model's parameters to significantly reduce the computational requirements while producing comparable results.

9) **RWKV:**
   > Receptance Weighted Key Value
   > ML systems -> Architecture -> Non-Transformer Architecture
   - Combines the **efficient inference** of Recurrent Neural Networks (***RNN***s) and **parallelizable training** of Transformers.
     - *Transformers* suffer from memory & computational complexity that scales quadratically with sequence lengths.
     - *RNN*s have linear scaling for memory and computational requirements but don't have parallelization & scalability.
   - RWKV formulates the model as **either** a Transformer **or** an RNN which parallelizes computations during training and maintains constant computation and memory complexity during inference.
     - RWKVs also reconcile tradeoffs between computational efficiency and model performance in sequence processing tasks.


## Parameters for Training LoRAs:
1. **VRAM**
   - under default settings - training with default parameters ≈ VRAM usage in text generation (with 1000+ tokens of context)
   - **higher VRAM** allocation allows higher ***batch sizes*** = **better quality training**
   - for large data, a higher cutoff length is beneficial -> more data loaded onto VRAM at one time.

2. **Rank**
   - sets the amount of learning you want.
   - setting a **low rank** (32 or lower) encourages the model to learn just the dialogue format (eg. Alpaca)
   - to train on project documentation, i.e. the bot fully understands and answers all questions regarding the project, a **high rank** is preferred.
   - **In General** : *Higher rank = more precise learning = more total context learned = more **VRAM** used for training*

3. **Learning Rate and Epochs**
   - how carefully you want it to learn, how "ok" or "not ok" is it for the not to lose unrelated understanding of the data.
   - controlled via 3 settings: 
      - *Total Epochs*
      - *Learning Rate*
         - controls how much change is made to the model with each token it sees. e.g: 3e-4 = 0.0003
         - higher values let training run faster but are more likely to corrupt prior data in the model.
         - **need to balance LR and Epochs**  
            `high LR + Low Epochs = very fast, LOW-quality Training`  
            `low LR + High Epochs = slow but HIGH quality Training`
      - *Scheduler* 
         - controls change-over-time as you train. Starts high, then goes low. 
         - balances getting initial data in and having better quality data over time. (*convex curve in LR*) 
4. **Loss** 
   - Value that quantifies how perfect the model is during training. 
   - Aim to keep this value as low as possible but not below (1.0) 
     - "0" loss = perfect model, the result is **NOT DESIRED** as it represents a broken/failed model, model has forgotten prior memories or severe overfitting has occurred in the training 
   - Loss value calculated via the difference between model outputting text from training vs. the actual output.

### Raw Text File settings for training LoRAs:
> When using Raw Text Files for the dataset, the text is automatically split into chunks based on **cutoff length** configured via:
   - **Overlap Length**
     - How much to overlap the chunks by
     - Prevents the model from learning strange mid-sentence cuts and instead aids in learning continual sentences that flow from the earlier text.
   - **Prefer NewLine Cut Length**
     - Sets max distance in characters to shift chunks towards newlines.
     - Prevents lines from abruptly starting to ending mid-sentence.
     - Prevents model from learning to cut off sentences randomly.
   - **Hard Cut String**
     - Sets a string that indicates a **hard cut** without overlap
     - Defaults to `(\n,\n,\n)`, meaning 3 newlines. -> *Trained chunks won't contain this string*
     - Allows insertion of unrelated text in the same text file but still ensures that the model won't be taught to randomly change the subject.
