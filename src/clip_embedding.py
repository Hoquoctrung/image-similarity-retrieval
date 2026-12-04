"""Trích xuất embedding ảnh bằng CLIP (thư viện transformers), tìm Top-K bằng cosine.

Cùng phong cách với histogram.py / retrieval.py: hàm phẳng, chạy từ thư mục gốc dự án.
Chỉ hàm encode_images mới đụng tới mô hình; muốn đổi sang mô hình khác thì đổi MODEL_NAME.
"""
import os

import numpy as np

MODEL_NAME = "openai/clip-vit-base-patch32"   # có thể thử "google/siglip2-base-patch16-224" (cần transformers mới)
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")
_MODELS = {}


def _load(model_name=MODEL_NAME):
    if model_name not in _MODELS:
        import torch
        from transformers import AutoModel, AutoProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel.from_pretrained(model_name).to(device).eval()
        processor = AutoProcessor.from_pretrained(model_name)
        _MODELS[model_name] = (model, processor, device)
    return _MODELS[model_name]


def encode_images(paths, model_name=MODEL_NAME, batch_size=16) -> np.ndarray:
    """Trả về ma trận (N, d) đã chuẩn hóa L2, nên tích vô hướng chính là cosine similarity."""
    import torch
    from PIL import Image

    model, processor, device = _load(model_name)
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
            inputs = processor(images=imgs, return_tensors="pt")
            f = model.get_image_features(pixel_values=inputs["pixel_values"].to(device))
            if not torch.is_tensor(f):               # một số bản transformers trả về object
                f = f.pooler_output
            out.append(f.float().cpu().numpy())
    feats = np.concatenate(out)
    return (feats / np.linalg.norm(feats, axis=1, keepdims=True)).astype(np.float32)


def build_clip_gallery(image_dir: str, model_name=MODEL_NAME, cache_path=os.path.join("results", "clip_gallery.npz")):
    """Trả về (danh sách ID, ma trận embedding). Có cache để demo không phải encode lại 50 ảnh."""
    files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(VALID_EXTS))
    ids = [os.path.splitext(f)[0] for f in files]
    paths = [os.path.join(image_dir, f) for f in files]
    sizes = np.array([os.path.getsize(p) for p in paths])

    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        if str(z["model"]) == model_name and list(z["ids"]) == ids and np.array_equal(z["sizes"], sizes):
            return ids, z["feats"]

    feats = encode_images(paths, model_name)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez(cache_path, ids=np.array(ids), feats=feats, sizes=sizes, model=np.array(model_name))
    return ids, feats


def topk_clip(query_path: str, query_id, gallery_ids: list, gallery_feats: np.ndarray, k: int = 5,
              model_name=MODEL_NAME) -> list:
    """Top-K ảnh gần nhất theo cosine, loại bỏ chính ảnh truy vấn (query_id=None nếu ảnh ngoài tập)."""
    q = encode_images([query_path], model_name)[0]
    sims = gallery_feats @ q
    order = np.argsort(-sims)
    return [gallery_ids[j] for j in order if gallery_ids[j] != query_id][:k]
