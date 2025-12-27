import os
import torch
import clip
import numpy as np
from PIL import Image

# Device setup → memilih GPU ("cuda") jika tersedia, jika tidak pakai CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model CLIP ViT-B/32 dan preprocess otomatis untuk resize, normalize, dll
model, preprocess = clip.load("ViT-B/32", device=device)

# Folder dataset gambar asli (DATASET INPUT)
input_folder = "C:/Users/Dzikri/OneDrive/Documents/Tugas final projek tkc/dataset/Batik Nitik 960 Images/"

# Folder output untuk menyimpan gambar hasil resize (224×224)
output_folder = "batik_resized/"
os.makedirs(output_folder, exist_ok=True)  # buat folder jika belum ada

print("📌 Resize gambar...")
for file in os.listdir(input_folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        # Buka gambar dan ubah menjadi RGB
        img = Image.open(os.path.join(input_folder, file)).convert("RGB")
        # Resize ke ukuran standar CLIP (224x224)
        img = img.resize((224, 224))
        # Simpan gambar hasil resize ke folder baru
        img.save(os.path.join(output_folder, file))

print("📌 Generate embedding CLIP...")
embeddings = []     # list untuk menyimpan embedding setiap gambar
filenames = []      # list untuk menyimpan nama file gambar

# Loop membaca semua gambar hasil resize
for file in os.listdir(output_folder):
    img_path = os.path.join(output_folder, file)

    # Preprocess gambar sesuai standar CLIP (normalize & resize)
    image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)

    # Encode gambar menjadi embedding CLIP
    with torch.no_grad():  # matikan gradient (karena hanya inference)
        emb = model.encode_image(image)  
        # Normalisasi embedding agar panjang vektor = 1 (wajib untuk FAISS)
        emb = emb / emb.norm(dim=-1, keepdim=True)

        # Simpan embedding dalam bentuk numpy
        embeddings.append(emb.cpu().numpy())
        filenames.append(file)  # simpan nama file gambar

# Gabungkan semua embedding ke satu array besar
embeddings = np.concatenate(embeddings, axis=0)

# Simpan embedding dan nama file ke dalam file .npy
np.save("embeddings.npy", embeddings)
np.save("filenames.npy", np.array(filenames))

print("✅ Selesai membuat embedding!")
