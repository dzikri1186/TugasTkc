import faiss
import numpy as np

print("📌 Membuat FAISS index...")

# Load embedding yang sudah dibuat di create_embeddings.py
emb = np.load("embeddings.npy").astype("float32")

# Buat FAISS index untuk cosine similarity
# FAISS IndexFlatIP = inner product, jika embedding sudah dinormalisasi → sama dengan cosine similarity
index = faiss.IndexFlatIP(emb.shape[1])

# Masukkan semua embedding ke index
index.add(emb)

# Simpan index ke file
faiss.write_index(index, "batik_index.faiss")

print("✅ FAISS index selesai dibuat!")
print("📁 File tersimpan sebagai: batik_index.faiss")
