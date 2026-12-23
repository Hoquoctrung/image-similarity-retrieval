import io
import os
import sys
import hashlib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# The interactive selector lives in app/; crop helpers live beside this file.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "app"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crop_component import rect_selector
from image_crop import clamp_pixel_coords, image_to_data_url, load_rgb_image

# Cấu hình trang web
st.set_page_config(page_title="CS232 - Image Similarity Retrieval", layout="wide")
st.title("Hệ thống Tìm kiếm Ảnh tương đồng (HSV & CLIP)")
st.caption("Đồ án cuối kỳ CS232 - Nhóm 7 | Hỗ trợ truy vấn bằng Hình ảnh & Văn bản (Text-to-Image)")

IMAGES_DIR = os.path.join("dataset", "images")
META_PATH = os.path.join("dataset", "metadata.csv")
EVAL_ADV_PATH = os.path.join("results", "evaluation_advanced.csv")


def compute_hsv_hist(pil_img, bins=(8, 8, 8)):
    img_rgb = np.array(pil_img.convert("RGB"))
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([img_hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist.flatten().astype(np.float32)


@st.cache_resource(show_spinner="Đang tải mô hình CLIP và trích xuất đặc trưng 50 ảnh...")
def load_system():
    # Đọc danh sách ảnh
    image_files = sorted([
        f for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    meta_map = {}
    if os.path.exists(META_PATH):
        meta_df = pd.read_csv(META_PATH)
        id_col = meta_df.columns[0]
        for _, r in meta_df.iterrows():
            meta_map[str(r[id_col]).strip()] = dict(r)

    # Tải mô hình CLIP
    model_name = "openai/clip-vit-base-patch32"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    hsv_features = {}
    clip_features = {}

    for fname in image_files:
        img_id = os.path.splitext(fname)[0]
        path = os.path.join(IMAGES_DIR, fname)
        pil_img = Image.open(path).convert("RGB")

        # 1. HSV Histogram
        hsv_features[img_id] = compute_hsv_hist(pil_img)

        # 2. CLIP Image Embedding (chuẩn hóa L2)
        inputs = processor(images=pil_img, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True)
        clip_features[img_id] = feats.cpu().numpy().flatten()

    return image_files, meta_map, hsv_features, clip_features, model, processor, device


def search_by_image(query_pil, method, top_k, hsv_features, clip_features, model, processor, device, query_id=None):
    scores = []
    if method == "CLIP Embedding (Cosine)":
        inputs = processor(images=query_pil.convert("RGB"), return_tensors="pt").to(device)
        with torch.no_grad():
            q_feat = model.get_image_features(**inputs)
            if not isinstance(q_feat, torch.Tensor):
                q_feat = q_feat.pooler_output
            q_feat = q_feat / q_feat.norm(dim=-1, keepdim=True)
        q_vec = q_feat.cpu().numpy().flatten()
        for img_id, vec in clip_features.items():
            sim = float(np.dot(q_vec, vec))
            scores.append((img_id, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
    else:
        q_hist = compute_hsv_hist(query_pil)
        for img_id, hist in hsv_features.items():
            if "Correlation" in method:
                sim = float(cv2.compareHist(q_hist, hist, cv2.HISTCMP_CORREL))
                scores.append((img_id, sim))
            else:
                dist = float(cv2.compareHist(q_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                scores.append((img_id, 1.0 - dist))  # đổi sang điểm càng cao càng giống
        scores.sort(key=lambda x: x[1], reverse=True)
    # Loại chính ảnh truy vấn (giống cách đánh giá trong báo cáo)
    return [s for s in scores if s[0] != query_id][:top_k]


def search_by_text(text_query, top_k, clip_features, model, processor, device):
    inputs = processor(text=[text_query], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        t_feat = model.get_text_features(**inputs)
        if not isinstance(t_feat, torch.Tensor):
            t_feat = t_feat.pooler_output
        t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
    t_vec = t_feat.cpu().numpy().flatten()
    scores = [(img_id, float(np.dot(t_vec, vec))) for img_id, vec in clip_features.items()]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


image_files, meta_map, hsv_features, clip_features, model, processor, device = load_system()

# Thanh bên (Sidebar)
with st.sidebar:
    st.header("Cấu hình truy vấn")
    mode = st.radio(
        "Chế độ tìm kiếm:",
        ["Tìm bằng Hình ảnh (Image-to-Image)", "Tìm bằng Văn bản (Text-to-Image)"]
    )
    top_k = st.slider("Số lượng ảnh trả về (Top-K):", min_value=1, max_value=10, value=5)

    if os.path.exists(EVAL_ADV_PATH):
        st.divider()
        st.subheader("Kết quả đánh giá (K=5)")
        st.dataframe(pd.read_csv(EVAL_ADV_PATH), hide_index=True, use_container_width=True)

# Giao diện chính
if mode == "Tìm bằng Hình ảnh (Image-to-Image)":
    col_left, col_right = st.columns([1, 2])
    with col_left:
        src_choice = st.radio("Chọn ảnh đầu vào:", ["Chọn từ dataset (50 ảnh)", "Tải ảnh từ máy tính"])
        method = st.selectbox(
            "Phương pháp so khớp:",
            ["CLIP Embedding (Cosine)", "HSV Histogram (Correlation)", "HSV Histogram (Bhattacharyya)"]
        )

        query_img = None
        query_image_id = None
        query_id = None
        if src_choice == "Chọn từ dataset (50 ảnh)":
            selected_file = st.selectbox("Ảnh truy vấn:", image_files, index=5)  # mặc định img_06.jpg
            query_path = os.path.join(IMAGES_DIR, selected_file)
            query_img = load_rgb_image(query_path)
            query_image_id = f"sample_{selected_file}_{os.path.getsize(query_path)}"
            query_id = os.path.splitext(selected_file)[0]
        else:
            uploaded = st.file_uploader("Tải ảnh lên (jpg, png):", type=["jpg", "jpeg", "png"])
            if uploaded:
                raw_bytes = uploaded.getvalue()
                query_img = load_rgb_image(io.BytesIO(raw_bytes))
                query_image_id = f"upload_{hashlib.md5(raw_bytes).hexdigest()}"

        if query_img is not None:
            st.markdown("**Khoanh vùng tìm kiếm (kéo chuột trên ảnh)**")
            query_w, query_h = query_img.size
            rect = rect_selector(
                image_id=query_image_id,
                image_url=image_to_data_url(query_img),
                orig_width=query_w,
                orig_height=query_h,
                key=f"rect_{query_image_id}",
            )
            coords = clamp_pixel_coords(rect, query_w, query_h) if rect else None
            if coords:
                query_img = query_img.crop(coords)
                st.image(query_img, caption="Vùng ảnh đang dùng để tìm kiếm", use_container_width=True)
                st.caption(f"Vùng chọn: ({coords[0]}, {coords[1]}) → ({coords[2]}, {coords[3]}) · {query_img.width}×{query_img.height} px")
            else:
                st.image(query_img, caption="Toàn bộ ảnh truy vấn", use_container_width=True)

    with col_right:
        st.subheader(f"Top-{top_k} ảnh tương đồng nhất ({method})")
        if query_img is not None:
            results = search_by_image(query_img, method, top_k, hsv_features, clip_features, model, processor, device, query_id)
            cols = st.columns(min(top_k, 5))
            for idx, (img_id, score) in enumerate(results):
                img_path = os.path.join(IMAGES_DIR, f"{img_id}.jpg")
                with cols[idx % 5]:
                    if os.path.exists(img_path):
                        st.image(img_path, caption=f"#{idx+1} {img_id}\nScore: {score:.4f}", use_container_width=True)
        else:
            st.info("Vui lòng chọn hoặc tải lên một ảnh để bắt đầu tìm kiếm.")

else:
    st.subheader("Tìm kiếm ảnh bằng mô tả văn bản (CLIP Text-to-Image)")
    text_query = st.text_input(
        "Nhập mô tả (tiếng Anh cho độ chính xác tốt nhất):",
        value="family birthday cake"
    )
    if st.button("Tìm kiếm") or text_query:
        if text_query.strip():
            results = search_by_text(text_query.strip(), top_k, clip_features, model, processor, device)
            st.markdown(f"**Top-{top_k} kết quả cho:** *\"{text_query}\"*")
            cols = st.columns(min(top_k, 5))
            for idx, (img_id, score) in enumerate(results):
                img_path = os.path.join(IMAGES_DIR, f"{img_id}.jpg")
                with cols[idx % 5]:
                    if os.path.exists(img_path):
                        st.image(img_path, caption=f"#{idx+1} {img_id}\nScore: {score:.4f}", use_container_width=True)
