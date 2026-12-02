import cv2
import numpy as np
from histogram import extract_hsv_histogram


def topk_hsv(query_path: str, query_id: str, gallery_ids: list, gallery_feats: np.ndarray, k: int = 5, metric: str = "correlation") -> list:
    """Tìm Top-K ảnh tương đồng nhất bằng HSV Histogram, loại bỏ chính ảnh truy vấn."""
    q_feat = extract_hsv_histogram(query_path)
    scores = []

    for g_id, g_feat in zip(gallery_ids, gallery_feats):
        if g_id == query_id:
            continue

        if metric == "correlation":
            score = cv2.compareHist(q_feat, g_feat, cv2.HISTCMP_CORREL)
        elif metric == "bhattacharyya":
            score = -cv2.compareHist(q_feat, g_feat, cv2.HISTCMP_BHATTACHARYYA)
        else:
            raise ValueError("Chỉ hỗ trợ metric 'correlation' hoặc 'bhattacharyya'")

        scores.append((g_id, float(score)))

    scores.sort(key=lambda x: x[1], reverse=True)
    return [item[0] for item in scores[:k]]