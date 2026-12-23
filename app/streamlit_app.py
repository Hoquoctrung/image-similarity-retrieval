import os, sys, tempfile

import cv2
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from histogram import build_hsv_gallery, extract_hsv_histogram

IMG_DIR = os.path.join(ROOT, "dataset", "images")


@st.cache_resource
def hsv_gallery():
    return build_hsv_gallery(IMG_DIR)


@st.cache_resource
def clip_gallery():
    from clip_embedding import build_clip_gallery
    return build_clip_gallery(IMG_DIR, cache_path=os.path.join(ROOT, "results", "clip_gallery.npz"))


def rank_hsv(path):
    ids, feats = hsv_gallery()
    q = extract_hsv_histogram(path)
    return [(i, cv2.compareHist(q, f, cv2.HISTCMP_CORREL)) for i, f in zip(ids, feats)]


def rank_clip(path):
    from clip_embedding import encode_images
    ids, feats = clip_gallery()
    return list(zip(ids, feats @ encode_images([path])[0]))


st.title("Truy vấn ảnh tương đồng")
methods = st.multiselect("Phương pháp", ["HSV", "CLIP"], default=["HSV", "CLIP"])
upload = st.file_uploader("Tải ảnh lên", type=["jpg", "jpeg", "png", "webp"])
sample = st.selectbox("Hoặc chọn ảnh trong tập dữ liệu", sorted(os.listdir(IMG_DIR)))

tmp = None
if upload:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upload.name)[1]) as f:
        f.write(upload.getvalue())
    path = tmp = f.name
    query_id = None
else:
    path = os.path.join(IMG_DIR, sample)
    query_id = os.path.splitext(sample)[0]

try:
    if cv2.imread(path) is None:
        st.error("Không đọc được ảnh này.")
        st.stop()
    st.image(path, caption="Ảnh truy vấn", width=300)
    files = {os.path.splitext(n)[0]: os.path.join(IMG_DIR, n) for n in os.listdir(IMG_DIR)}
    for name in methods:
        st.subheader(name + (" (correlation)" if name == "HSV" else " (cosine)"))
        scores = (rank_hsv if name == "HSV" else rank_clip)(path)
        top = sorted((s for s in scores if s[0] != query_id), key=lambda s: -s[1])[:5]
        for col, (img_id, score) in zip(st.columns(5), top):
            col.image(files[img_id], caption=f"{img_id}: {score:.3f}")
finally:
    if tmp:
        os.remove(tmp)
