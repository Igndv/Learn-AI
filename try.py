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

print(torch.sum(attention_matrix[0]))