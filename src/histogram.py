import os
import cv2
import numpy as np


def extract_hsv_histogram(image_path: str, bins=(8, 8, 8)) -> np.ndarray:
    """Trích xuất đặc trưng HSV Color Histogram 8x8x8 bins và chuẩn hóa L1."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Không thể đọc ảnh tại: {image_path}")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist.flatten().astype(np.float32)


def build_hsv_gallery(image_dir: str):
    """Đọc toàn bộ ảnh trong thư mục và trả về danh sách ID cùng ma trận đặc trưng."""
    image_ids = []
    features = []
    valid_exts = (".jpg", ".jpeg", ".png", ".webp")
    files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(valid_exts)])

    for fname in files:
        img_id = os.path.splitext(fname)[0]
        path = os.path.join(image_dir, fname)
        feat = extract_hsv_histogram(path)
        image_ids.append(img_id)
        features.append(feat)

    return image_ids, np.array(features, dtype=np.float32)