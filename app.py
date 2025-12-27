import streamlit as st
from PIL import Image
from search import search_image, search_text
import base64

# ======================================================
# 1. PAGE CONFIG — HARUS PALING ATAS
# ======================================================
st.set_page_config(
    page_title="RAG Batik Retrieval System",
    page_icon="🎨",
    layout="wide"
)

# ======================================================
# 2. BACKGROUND FUNCTION
# ======================================================
def add_bg_from_local(image_path):
    with open(image_path, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg_from_local(
    r"C:\Users\Dzikri\OneDrive\Documents\Tugas final projek tkc\aesthetic-paisley-background-abstract-pattern-white-vector_53876-154375.avif"
)

# ======================================================
# 3. GLOBAL CSS — FIX RADIO BUTTON
# ======================================================
st.markdown("""
<style>

/* FONT */
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}

/* ================= HEADER ================= */
.title-container {
    padding: 25px;
    text-align: center;
    background: rgba(255,255,255,0.75);
    border-radius: 15px;
    margin-bottom: 25px;
    backdrop-filter: blur(5px);
}
.title-text {
    font-size: 45px;
    font-weight: 800;
    color: #222;
}
.subtitle-text {
    font-size: 18px;
    color: #444;
}

/* ================= CARD ================= */
.card {
    background: rgba(255,255,255,0.65);
    padding: 25px;
    border-radius: 15px;
    margin-bottom: 25px;
    backdrop-filter: blur(10px);
}

/* ================= RADIO — FIX TOTAL ================= */

/* Judul: "Pilih metode pencarian:" */
div[data-baseweb="radio"] > div:first-child {
    color: white !important;
    font-size: 22px;
    font-weight: 700;
}

/* Semua teks opsi radio */
div[data-baseweb="radio"] label,
div[data-baseweb="radio"] span {
    color: white !important;
    font-size: 20px !important;
    font-weight: 600 !important;
}

/* Bulatan radio */
input[type="radio"] {
    accent-color: white !important;
}

/* Posisi horizontal */
div[data-baseweb="radio"] > div {
    display: flex;
    justify-content: center;
    gap: 30px;
}

/* ================= BUTTON ================= */
.stButton button {
    background-color: #6A0DAD;
    color: white;
    border-radius: 10px;
    padding: 12px 30px;
    border: none;
    font-size: 17px;
}
.stButton button:hover {
    background-color: #530b88;
}

</style>
""", unsafe_allow_html=True)

# ======================================================
# 4. HEADER
# ======================================================
st.markdown("""
<div class="title-container">
    <div class="title-text">🎨 RAG Batik Retrieval System</div>
    <div class="subtitle-text">
        Sistem temu balik citra batik berbasis <b>CLIP + FAISS</b><br>
        Cari gambar batik berdasarkan <b>gambar</b> atau <b>teks deskripsi</b>
    </div>
</div>
""", unsafe_allow_html=True)

# ======================================================
# 5. RADIO
# ======================================================
tab_selection = st.radio(
    "Pilih metode pencarian:",
    ["Cari dengan Gambar", "Cari dengan Teks"],
    horizontal=True
)

# ======================================================
# 6A. TAB GAMBAR
# ======================================================
if tab_selection == "Cari dengan Gambar":
    st.markdown('<div class="card"><h3>📤 Upload Gambar Batik Anda</h3>', unsafe_allow_html=True)

    uploaded = st.file_uploader("", type=["jpg", "jpeg", "png"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, width=350)

        with st.spinner("⏳ Mencari gambar paling mirip..."):
            results = search_image(img, top_k=5)

        st.write("### 🔍 Top-5 Hasil Retrieval")
        cols = st.columns(5)

        for i, filename in enumerate(results):
            with cols[i]:
                st.image(
                    Image.open(f"batik_resized/{filename}"),
                    caption=filename,
                    use_container_width=True
                )

    st.markdown("</div>", unsafe_allow_html=True)

# ======================================================
# 6B. TAB TEKS
# ======================================================
else:
    st.markdown('<div class="card"><h3>📝 Masukkan Deskripsi Batik</h3>', unsafe_allow_html=True)

    query = st.text_input("Contoh: 'motif garis kotak hitam putih'")

    if query:
        with st.spinner("⏳ Sedang mencari..."):
            results = search_text(query, top_k=5)

        st.write("### 🔍 Top-5 Hasil Pencarian Teks")
        cols = st.columns(5)

        for i, filename in enumerate(results):
            with cols[i]:
                st.image(
                    Image.open(f"batik_resized/{filename}"),
                    caption=filename,
                    use_container_width=True
                )

    st.markdown("</div>", unsafe_allow_html=True)

# ======================================================
# FOOTER
# ======================================================
st.markdown(
    "<br><center style='color:white;'>© 2025 — Sistem RAG Batik | Dibuat oleh Dzikri</center>",
    unsafe_allow_html=True
)
