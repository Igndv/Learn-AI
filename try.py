#Training steps : Tokenize, Dictioanry, Embedding

import torch
import torch.nn as nn

# Dictionary
vocab = {"deva":0, "builds":1, "ai":2, "robots":3}
vocab_size = len(vocab)

# Vector Dimention (3 dimentional)
embedding_dim = 3

# Create pytorch embedding -> it neds num_embeddings, embedding_dim
word_embeddings = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)

# Input
sentence = ["deva", "builds", "robots"]

# Convert sentence into vector

# Create a dictionary of unique words
dict = {vocab: i for i, vocab in enumerate(set(sentence))}

indices = torch.tensor([vocab[w] for w in sentence], dtype=torch.long)

sentence_tensor = torch.tensor(indices)

embeddings = word_embeddings(sentence_tensor)

row0 = embeddings[0]

row2 = embeddings[2]

result = torch.dot(row0, row2)

print(result)