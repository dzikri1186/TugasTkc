import os
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from search import search_image, model, preprocess, index   # pakai CLIP + FAISS dari search.py

# ----------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------
DATASET_DIR = "batik_resized"
FILENAMES = np.load("filenames.npy")
NUM_QUERIES = 20               # jumlah query random
KS = [1, 3, 5, 10]             # nilai K untuk evaluasi

# ----------------------------------------------------------
# FUNGSI Hitung Cosine Similarity
# ----------------------------------------------------------
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ----------------------------------------------------------
# FUNGSI untuk hitung Average Precision (AP)
# ----------------------------------------------------------
def average_precision(relevant_set, retrieved_list):
    hits = 0
    sum_prec = 0
    for i, img in enumerate(retrieved_list, start=1):
        if img in relevant_set:
            hits += 1
            sum_prec += hits / i
    return sum_prec / len(relevant_set) if len(relevant_set) > 0 else 0

# ----------------------------------------------------------
# Siapkan evaluasi
# ----------------------------------------------------------
precision_scores = {k: [] for k in KS}
recall_scores = {k: [] for k in KS}
ap_scores = []
cosine_scores = []

# pilih N query random
random_queries = random.sample(list(FILENAMES), NUM_QUERIES)

print("📌 Mengambil", NUM_QUERIES, "query acak untuk evaluasi...")
print("------------------------------------------------------")

for q in random_queries:

    query_path = os.path.join(DATASET_DIR, q)
    if not os.path.exists(query_path):
        continue

    # LOAD query
    img = Image.open(query_path).convert("RGB")

    # Cari hasil top-10 (mak K)
    results = search_image(img, top_k=max(KS))

    # Label infer dari nama file (bagian sebelum underscore)
    label_query = q.split("_")[0].lower()
    relevant_set = [f for f in FILENAMES if f.split("_")[0].lower() == label_query and f != q]

    # Hitung AP (Average Precision)
    ap = average_precision(relevant_set, results)
    ap_scores.append(ap)

    # Hitung Cosine Similarity CLIP vs tiap result
    image_pre = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        emb_q = model.encode_image(image_pre)
        emb_q = emb_q.cpu().numpy().flatten()

    cos_vals = []
    for f in results:
        fpath = os.path.join(DATASET_DIR, f)
        im2 = Image.open(fpath).convert("RGB")
        with torch.no_grad():
            emb2 = model.encode_image(preprocess(im2).unsqueeze(0)).cpu().numpy().flatten()
        cos_vals.append(cosine_similarity(emb_q, emb2))

    cosine_scores.append(np.mean(cos_vals))

    # Precision@K dan Recall@K
    for K in KS:
        topk = results[:K]
        true_positive = sum([1 for r in topk if r in relevant_set])
        total_relevant = len(relevant_set)

        precision = true_positive / K
        recall = true_positive / total_relevant if total_relevant > 0 else 0

        precision_scores[K].append(precision)
        recall_scores[K].append(recall)

# ----------------------------------------------------------
# HITUNG RATA-RATA
# ----------------------------------------------------------
mean_precision = {k: np.mean(precision_scores[k]) for k in KS}
mean_recall = {k: np.mean(recall_scores[k]) for k in KS}
mean_cosine = np.mean(cosine_scores)
mAP = np.mean(ap_scores)

print("📊 HASIL EVALUASI SISTEM")
print("------------------------------------------------------")
for K in KS:
    print(f"Precision@{K}: {mean_precision[K]:.4f} | Recall@{K}: {mean_recall[K]:.4f}")

print(f"\nCosine Similarity rata-rata : {mean_cosine:.4f}")
print(f"mAP (Mean Average Precision) : {mAP:.4f}")

# ----------------------------------------------------------
# SIMPAN TABEL KE CSV
# ----------------------------------------------------------
df = pd.DataFrame({
    "K": KS,
    "Precision": [mean_precision[k] for k in KS],
    "Recall": [mean_recall[k] for k in KS],
})
df["mAP"] = mAP
df["CosineSimilarity"] = mean_cosine

df.to_csv("performance_results.csv", index=False)
print("\n📁 Tabel performa disimpan ke: performance_results.csv")

# ----------------------------------------------------------
# GRAFIK Precision@K
# ----------------------------------------------------------
plt.figure(figsize=(7,5))
plt.plot(KS, [mean_precision[k] for k in KS], marker='o')
plt.title("Precision@K")
plt.xlabel("K")
plt.ylabel("Precision")
plt.grid(True)
plt.savefig("precision_at_k.png")
plt.show()

# ----------------------------------------------------------
# GRAFIK Recall@K
# ----------------------------------------------------------
plt.figure(figsize=(7,5))
plt.plot(KS, [mean_recall[k] for k in KS], marker='o')
plt.title("Recall@K")
plt.xlabel("K")
plt.ylabel("Recall")
plt.grid(True)
plt.savefig("recall_at_k.png")
plt.show()

print("\n📁 Grafik disimpan sebagai precision_at_k.png dan recall_at_k.png")
print("🎉 Evaluasi selesai!")
