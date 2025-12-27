import numpy as np

print("SCRIPT JALAN")

emb = np.load("embeddings.npy")
print("Shape embedding:", emb.shape)
print("Contoh embedding pertama:", emb[0])
