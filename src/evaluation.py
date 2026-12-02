import os
import pandas as pd
from histogram import build_hsv_gallery
from retrieval import topk_hsv


def hit_at_5(predictions: dict, ground_truth: dict) -> float:
    """Tính tỷ lệ truy vấn có ít nhất 1 ảnh đúng trong Top-5."""
    if not ground_truth:
        return 0.0
    hits = 0
    for q_id, rel_ids in ground_truth.items():
        top5 = predictions.get(q_id, [])
        if any(pred in rel_ids for pred in top5):
            hits += 1
    return hits / len(ground_truth)


def evaluate_hsv(image_dir: str, queries_csv: str, output_csv: str, metric: str = "correlation"):
    """Chạy đánh giá trên file queries.csv (khi đã có đủ 50 ảnh và ground truth)."""
    gallery_ids, gallery_feats = build_hsv_gallery(image_dir)
    df_queries = pd.read_csv(queries_csv)

    ground_truth = {}
    for _, row in df_queries.iterrows():
        q_id = str(row["query_id"]).strip()
        raw_rel = str(row["relevant_ids"]).replace(",", ";")
        ground_truth[q_id] = {x.strip() for x in raw_rel.split(";") if x.strip()}

    predictions = {}
    rows = []

    for q_id in ground_truth:
        q_path = os.path.join(image_dir, f"{q_id}.jpg")
        top5 = topk_hsv(q_path, q_id, gallery_ids, gallery_feats, k=5, metric=metric)
        predictions[q_id] = top5
        is_hit = int(any(p in ground_truth[q_id] for p in top5))
        rows.append({"query_id": q_id, "hsv_top5": ";".join(top5), "hit": is_hit})

    score = hit_at_5(predictions, ground_truth)
    print(f"[HSV - {metric}] Hit@5 = {score:.2f} ({sum(r['hit'] for r in rows)}/{len(rows)})")
    pd.DataFrame(rows).to_csv(output_csv, index=False)


if __name__ == "__main__":
    img_folder = os.path.join("dataset", "images")
    ids, feats = build_hsv_gallery(img_folder)
    print(f"Kiểm tra thành công: Đã đọc {len(ids)} ảnh. Kích thước vector HSV: {feats.shape}")

    if len(ids) >= 6:
        sample_id = ids[0]
        sample_path = os.path.join(img_folder, f"{sample_id}.jpg")
        top5_test = topk_hsv(sample_path, sample_id, ids, feats, k=5, metric="correlation")
        print(f"Chạy thử Top-5 cho {sample_id}: {top5_test}")