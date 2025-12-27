import torch
import clip
import numpy as np
import faiss
from PIL import Image

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Load FAISS index & filenames
index = faiss.read_index("batik_index.faiss")
filenames = np.load("filenames.npy")

def search_image(img, top_k=5):
    """Search most similar images using CLIP + FAISS (input: image)"""

    # Preprocess image
    image = preprocess(img).unsqueeze(0).to(device)

    # Encode with CLIP
    with torch.no_grad():
        emb = model.encode_image(image)
        emb = emb / emb.norm(dim=-1, keepdim=True)

    emb = emb.cpu().numpy().astype("float32")

    # FAISS vector search
    scores, idx = index.search(emb, top_k)

    return filenames[idx[0]]


def search_text(text, top_k=5):
    """Search most similar images using CLIP + FAISS (input: text)"""

    # Tokenize text
    text_tokens = clip.tokenize([text]).to(device)

    # Encode with CLIP
    with torch.no_grad():
        emb = model.encode_text(text_tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)

    emb = emb.cpu().numpy().astype("float32")

    # FAISS vector search
    scores, idx = index.search(emb, top_k)

    return filenames[idx[0]]
