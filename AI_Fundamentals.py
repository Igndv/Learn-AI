# Fundamentals Of AI
# ----------------------------------------


# 1. Dot Product and Matrix Multiplication

# -. Dot Product of Vectors means the similarity of two vectors being the same or near.
# -. Dot Product function : $$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\| \|\mathbf{b}\| \cos(\theta)$$
#       If two vectors point in the same direction cos(0) = 1. The product is MAXIMIZED. (High Similarity).
#       If two vectors are perpendicular cos(90) = 0. The product is ZERO. (No relation).
#       If two vectors point in opposite directions cos(180) = -1. The product is NEGATIVE. (Opposites).
# When your Face Recognition system says "This face matches Deva," it’s because the Dot Product of the "Camera Face Vector" and "Deva's Stored Face Vector" was a high number.

# -. Matrix multiplication is the fundamental building block of a linear layer (or Dense Layer) in a NN

def calculate_dot_product(vec_a: list, vec_b: list) -> float:

    #Check for different lenghts of vector processed
    if len(vec_a) != len(vec_b):
        #Error if not same (blocking process)
        raise ValueError(f"Shape Mismatch: {len(vec_a)} vs {len(vec_b)}")
    return sum(a * b for a, b in zip(vec_a, vec_b)) #Zip : maps A and B according to index (A1, A2, A3),(B1, B2, B3) -> (A1, B1),(A2, B2),(A3, B3)

def matrix_vector_multiply(matrix: list[list], vector: list) -> list:
    # 1. Error statement first (what a matrix should not look like)
    if not matrix or not matrix[0]:
        return []
    
    # Check if the shape is correct (matrix column -> vector row)
    # The number of columns in the matrix (length of the first row) 
    # MUST equal the length of the vector.
    num_columns = len(matrix[0]) #Number of columns
    if len(vector) != num_columns: #Check if they are the same shape
        raise ValueError(f"Shape Error: Matrix columns ({num_columns}) != Vector length ({len(vector)})") #If not error (process blocked)
    
    # 2. The Calculation
    # We take the dot product of each row in the matrix with the target vector.
    result_vector = [] #Append for every calculation
    for row in matrix:
        dot_val = calculate_dot_product(row, vector)
        result_vector.append(dot_val) #Appen to result vector
        
    return result_vector

# Test Execution
matrix = [
    [1, 2, 3],
    [4, 5, 6]
]
vector = [1, 1, 1]

print(matrix_vector_multiply(matrix, vector)) 
# Output: [6, 15]

#----------------------------------

# 2. Calculus (Gradient Descent)

# -. Loss Function is the supposed error of the model depending on weights : for example L(w) = W^2
#       If w = 4, your Loss is 16. You want the Loss to be 0.
#       To figure out which direction to move w, we take the derivative of the Loss function with respect to w.Using basic power-rule calculus, the derivative is : L`(w) = 2w (Gradient)

# -. Gradient measure the Rate of Change (from the input how much does the output changes?)
# -. Weight can go left or right according to the gradient :
#       If w = 4, the slope is 2(4) = 8. A positive slope means the function is going up as you move right. 
#       To go down, you must move left (decrease w).If w = -4, the slope is 2(-4) = -8. 
#       A negative slope means the function is going down as you move right. To continue going down, you must move right (increase w).

# -. To update the weight, we subtract a fraction of the gradient from the current weight. This fraction is called the Learning Rate (alpha).

# Why the Learning Rate (alpha) matters:
#       Too high: You take giant steps. You will step right over the valley and bounce up the other side. The model diverges (Loss explodes to NaN).
#       Too low: You take microscopic steps. The model will take weeks to train, or it will get stuck in a small ditch (a local minimum) and never find the true bottom.

# What it look like : 

def loss_function(w: float) -> float:
    # L(w) = w^2
    return w ** 2

def gradient(w: float) -> float:
    # dL/dw = 2w
    return 2 * w

def gradient_descent(start_w: float, learning_rate: float, epochs: int):
    w = start_w
    
    for i in range(epochs):
        # 1. Calculate the current slope (gradient)
        grad = gradient(w)
        
        # 2. Update the weight
        w_new = w - (learning_rate * grad)
        
        # 3. Calculate new loss for monitoring
        loss = loss_function(w_new)
        
        print(f"Epoch {i+1}: w = {w_new:.4f}, Loss = {loss:.4f}, Gradient = {grad:.4f}")
        
        w = w_new
        
    return w

# Let's start with a terrible weight (w = 10) and a learning rate of 0.1
optimal_w = gradient_descent(start_w=10.0, learning_rate=0.1, epochs=15)

# This is for updating the a real neuron
def loss_function(w: float, b: float, X: list, Y_true: list) -> float:
    # 1. Edge Case: Empty lists
    if len(X) == 0 or len(X) != len(Y_true):
        raise ValueError("X and Y_true must be the same length and not empty.")
    
    N = len(X)
    total_error = 0.0  # This represents the start of our summation (Sigma)
    
    # 2. The Summation Loop
    for x_i, y_i in zip(X, Y_true):
        # Calculate the error for this specific data point
        point_error = (w * x_i + b - y_i) ** 2
        total_error += point_error
        
    # 3. The Mean (divide by N)
    mean_squared_error = total_error / N
    
    return mean_squared_error

def gradientW(w: float, b: float, x: list, y_true: list) -> float:
    # 1. Edge Case: Empty lists
    if len(x) == 0 or len(x) != len(y_true):
        raise ValueError("x and y_true must be the same length and not empty.")
    
    N = len(x)
    total_error = 0.0  # This represents the start of our summation (Sigma)
    
    # 2. The Summation Loop
    for x_i, y_i in zip(x, y_true):
        # Calculate the error for this specific data point
        point_error = 2 * x_i * (w * x_i + b - y_i)
        total_error += point_error

    # 3. The Mean (divide by N)
    mean_gradient = total_error / N
    
    return mean_gradient

def gradientB(w: float, b: float, x: list, y_true: list) -> float:

    # 1. Edge Case: Empty lists
    if len(x) == 0 or len(x) != len(y_true):
        raise ValueError("x and y_true must be the same length and not empty.")
    
    N = len(x)
    total_error = 0.0  # This represents the start of our summation (Sigma)
    
    # 2. The Summation Loop
    for x_i, y_i in zip(x, y_true):
        # Calculate the error for this specific data point
        point_error = 2 * (w * x_i + b - y_i)
        total_error += point_error
        
    # 3. The Mean (divide by N)
    mean_gradient = total_error / N
    
    return mean_gradient 

def train_neuron(x: list, y_true: list, start_w: float, start_b: float, learning_rate: float, epochs: int):
    w = start_w
    b = start_b
    
    for i in range(epochs):
        # 1. Pass ALL required arguments
        gradW = gradientW(w, b, x, y_true)
        gradB = gradientB(w, b, x, y_true)

        # 2. Update parameters
        w_new = w - (learning_rate * gradW)
        b_new = b - (learning_rate * gradB)
        
        # 3. Calculate loss using the CORRECT positional order
        loss = loss_function(w_new, b_new, x, y_true) #w: float, b: float, X: list, Y_true: list
        
        print(f"Epoch {i+1}: w = {w_new:.4f}, b = {b_new:.4f}, Loss = {loss:.4f}")
        
        w = w_new
        b = b_new
        
    return w, b

# Example Execution:
# Let's say the true relationship is y = 3x + 2. 
# We pass x=1, so y_true should be 5.

X_data = [1.0, 2.0, 3.0, 4.0]
Y_data = [5.0, 7.0, 9.0, 11.0]

final_w, final_b = train_neuron(X_data, Y_data, start_w=0.0, start_b=1.0, learning_rate=0.1, epochs=20)

#------------------------------------------------------------------------------------------------------------------------------------

#3. PyTorch

# In real training we use PyTorch to optimized all the calculations all at once using GPU (use highly optimized C++ and CUDA)
# These are the differences :

# Your Python Code,              PyTorch Equivalent,                         What it does
#---------------------------------------------------------------------------------------------------------------
#"[1.0, 2.0, 3.0]",             "torch.tensor([1.0, 2.0, 3.0])",            Moves data into highly optimized memory structures (Tensors).
#loss_function(...),            nn.MSELoss(),                               Calculates the Mean Squared Error.
#gradientW() & gradientB(),     loss.backward(),                            Automatically calculates all partial derivatives using the Chain Rule (Autograd).
#w = w - (lr * grad),           optimizer.step(),                           Updates the weights.
#total_gradient = 0.0,          optimizer.zero_grad(),                      Clears the old gradients before the next loop.

# THE WHOLE PROCESS OF TRAINING

#Training steps : Input the pred function with input, calculate loss (bandingin Y_pred and Y_true), zero out the gradients (clean memory) : optimizer.zero_grad(), calculate gradient : loss.backward(), update weight, optimizer.step()

import torch
import torch.nn as nn
import torch.optim as optim

# 1. THE DATA
X = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(-1, 1)
Y_true = torch.tensor([5.0, 7.0, 9.0, 11.0]).view(-1, 1)

# 2. THE MODEL
model = nn.Linear(in_features=1, out_features=1)

# 3. THE LOSS FUNCTION & OPTIMIZER
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

epochs = 100

for i in range(epochs):
    # STEP 1: Forward Pass (Predict)
    # We pass the data X into the model. Under the hood, this does (X * w + b)
    Y_pred = model(X)
    
    # STEP 2: Calculate Loss
    # Compare the prediction to the ground truth.
    loss = criterion(Y_pred, Y_true)
    
    # STEP 3: Zero Gradients
    # Wipe the optimizer's memory clean from the previous epoch.
    optimizer.zero_grad()
    
    # STEP 4: Calculate Gradients (Backward Pass)
    # PyTorch uses Autograd to calculate dL/dw and dL/db for every parameter.
    loss.backward()
    
    # STEP 5: Update Weights
    # The optimizer takes a step down the gradient to reduce the loss.
    optimizer.step()
    
    if (i + 1) % 10 == 0:
        print(f"Epoch {i+1}: Loss = {loss.item():.4f}")


#----------------------------------------------------------------------------------------------------\\

#Natural Language Processing

# -. The input from X=[1.0,2.0,3.0] changes to X = "This is Surabaya", the NN can's process words and sentence with grammar together.
# -. Therefore we must translate it into mathematics

# -. 3 Step of converting language to math : 
#       1. Tokenization : chop the sentence into words -> into maths called "Tokens"
#           -> There are word-level tokenization ["This", "is", "Surabaya"]. ITS A BAD METHOD (fails to see made up words)
#           -> We also have Character-level Tokenization : ["T", "h", "i", "s"...]. THIS IS ALSO BAD (too much memory usage, context windows cant hold that much)
#           -> THE GOOD METHOD : Sub-word Tokenization (BPE/WordPiece) : Deva is building = ["Dev", "##a", "is", "build", "##ing"]. This is what GPT-4 and Llama 3 use. It breaks rare words into common chunks.

#       2. Dictionary : we id every token out model knows into a unique integer ID
#           -> Example : This is Surabaya
#               "This" = ID : 0
#               "is" = ID : 1
#               "Surabaya" = ID : 2
#           -> So the sentence becomes a list of integers : X = [0, 1, 2]
#       *ATTENTION : YOU CANT JUST CONVERT TO TENSOR AND PUT IN  A nn.Linear LIKE BEFORE, BECAUSE THE ID OF WORDS DONT HAVE RELATION TO 1 AND ANOTHER*
# 
#       3. Embeddings (Vector Space) : put the integer ID and map it to a high dimentional dense vector
#           -> instead of using "This" = 1, we say "This" is a vector of -> "This" = [0.8, -0.2, 0.9, 0.1]
#           -> From the vectors you can see the closeness/likelyness that the words have the same meaning (relation) -> nn.Embedding
#           -> To get the likelyness, it calculate the dot product of two vectors to see how relatable those words are.

# -. Vector are not hardcoded, they start as random numbers but gradually with more training it adjust based on similarity and training to push the similar ones close together and the not so similar away.

# Example :
import torch
import torch.nn as nn

# 1. Setup
vocab = {"deva":0, "builds":1, "ai":2, "robots":3}
word_embeddings = nn.Embedding(num_embeddings=len(vocab), embedding_dim=3)
sentence = ["deva", "builds", "robots"]

# 2. Clean Tensor Conversion (One step, no useless dictionaries)
indices = torch.tensor([vocab[w] for w in sentence], dtype=torch.long)
embeddings = word_embeddings(indices) # Shape: (3, 3)

# 3. Extract Vectors (KEEP THEM AS VECTORS)
vec_deva = embeddings[0]
vec_robots = embeddings[2]

# 4. The Math (Dot Product divided by Norms)
dot_product = torch.dot(vec_deva, vec_robots)
norm_deva = torch.norm(vec_deva)
norm_robots = torch.norm(vec_robots)

cosine_similarity = dot_product / (norm_deva * norm_robots)

print(f"Cosine Similarity: {cosine_similarity.item():.4f}")

# This is for getting the whole multiplication of the whole embedding for similarities

import torch
import torch.nn as nn

# 1. Setup
vocab = {"deva":0, "builds":1, "ai":2, "robots":3}
word_embeddings = nn.Embedding(num_embeddings=len(vocab), embedding_dim=3)
sentence = ["deva", "builds", "robots"]

# 2. Get the word vectors
indices = torch.tensor([vocab[w] for w in sentence], dtype=torch.long)
embeddings = word_embeddings(indices) # Shape is (3, 3)

# ==========================================
# YOUR TASK IS HERE:
# 3. Multiply 'embeddings' by 'embeddings.T' using torch.matmul()
attention_matrix = torch.matmul(embeddings, embeddings.T)

# 4. Print the matrix
print(attention_matrix)
# ==========================================

#-------------------------------------------------------------------------------------------------

# The Probability Distribution (Softmax)

# We already get the whole similarity score for every vector in the matrix, but we need the scores in percentage
# To convert raw Logits into Probabilities, we use the single most important activation function in Deep Learning: The Softmax Function.

import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Setup
vocab = {"deva":0, "builds":1, "ai":2, "robots":3}
word_embeddings = nn.Embedding(num_embeddings=len(vocab), embedding_dim=3)
sentence = ["deva", "builds", "robots"]

# 2. Get the word vectors
indices = torch.tensor([vocab[w] for w in sentence], dtype=torch.long)
embeddings = word_embeddings(indices) # Shape is (3, 3)

# ==========================================
# YOUR TASK IS HERE:
# 3. Multiply 'embeddings' by 'embeddings.T' using torch.matmul()
attention_matrix = torch.matmul(embeddings, embeddings.T)

attention_matrix = F.softmax(attention_matrix, dim=-1)

# 4. Print the matrix
print(attention_matrix)
# ==========================================

# Congrats now the result is with percentage, you can see the similarity percentage