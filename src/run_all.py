"""Chạy HSV Histogram và CLIP trên 10 truy vấn, lưu results/*.csv và in Hit@5.

Chạy từ thư mục gốc của dự án:
    python src/run_all.py               # HSV (Correlation + Bhattacharyya) và CLIP
    python src/run_all.py --skip-clip   # chỉ HSV (chưa cần cài torch)
"""
import argparse
import os

import pandas as pd

from evaluation import hit_at_5
from histogram import build_hsv_gallery
from retrieval import topk_hsv

IMG_DIR = os.path.join("dataset", "images")
QUERIES_CSV = os.path.join("dataset", "queries", "queries.csv")
RESULTS_DIR = "results"


def load_ground_truth(path=QUERIES_CSV):
    df = pd.read_csv(path)
    gt = {}
    for _, row in df.iterrows():
        raw = str(row["relevant_ids"]).replace(",", ";")
        gt[str(row["query_id"]).strip()] = {x.strip() for x in raw.split(";") if x.strip()}
    return gt


def first_rank(ranked, relevant):
    """Thứ hạng (từ 1) của ảnh đúng đầu tiên trong toàn bộ bảng xếp hạng."""
    return next((r + 1 for r, t in enumerate(ranked) if t in relevant), None)


def run_method(name, gt, rank_fn):
    """rank_fn(query_id) -> toàn bộ ID đã xếp hạng, đã loại ảnh truy vấn."""
    rows, preds = [], {}
    for q_id, rel in gt.items():
        ranked = rank_fn(q_id)
        top5 = ranked[:5]
        preds[q_id] = top5
        rows.append({
            "query_id": q_id,
            "relevant_ids": ";".join(sorted(rel)),
            "top5": ";".join(top5),
            "hit": int(any(p in rel for p in top5)),
            "first_correct_rank": first_rank(ranked, rel),
            "precision_at_5": len(rel & set(top5)) / 5,
            "recall_at_5": len(rel & set(top5)) / len(rel),
        })
    hits = sum(r["hit"] for r in rows)
    print(f"[{name}] Hit@5 = {hit_at_5(preds, gt):.2f} ({hits}/{len(rows)})")
    return pd.DataFrame(rows)


def summarize(name, df):
    return {"method": name, "hit_at_5": df["hit"].mean(), "precision_at_5": df["precision_at_5"].mean(),
            "recall_at_5": df["recall_at_5"].mean(), "mrr": (1 / df["first_correct_rank"]).mean()}


def save_metrics(rows):
    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    table.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"), index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-clip", action="store_true")
    args = ap.parse_args(argv)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    gt = load_ground_truth()
    ids, feats = build_hsv_gallery(IMG_DIR)
    assert len(ids) == 50, f"Cần đúng 50 ảnh trong {IMG_DIR} (hiện có {len(ids)})"
    missing = sorted({x for q, rel in gt.items() for x in {q, *rel}} - set(ids))
    assert not missing, f"queries.csv có ID không tồn tại trong tập ảnh: {missing}"

    def qpath(q):
        return os.path.join(IMG_DIR, f"{q}.jpg")

    hist_df = run_method("HSV - correlation", gt,
                         lambda q: topk_hsv(qpath(q), q, ids, feats, k=len(ids), metric="correlation"))
    hist_df.to_csv(os.path.join(RESULTS_DIR, "histogram_results.csv"), index=False)

    bhat_df = run_method("HSV - bhattacharyya", gt,
                         lambda q: topk_hsv(qpath(q), q, ids, feats, k=len(ids), metric="bhattacharyya"))
    bhat_df.to_csv(os.path.join(RESULTS_DIR, "histogram_bhattacharyya_results.csv"), index=False)

    metrics = [summarize("HSV correlation", hist_df), summarize("HSV bhattacharyya", bhat_df)]
    if args.skip_clip:
        save_metrics(metrics)
        return

    from clip_embedding import MODEL_NAME, build_clip_gallery, topk_clip

    c_ids, c_feats = build_clip_gallery(IMG_DIR)
    clip_df = run_method(f"CLIP {MODEL_NAME} - cosine", gt,
                         lambda q: topk_clip(qpath(q), q, c_ids, c_feats, k=len(c_ids)))
    clip_df.to_csv(os.path.join(RESULTS_DIR, "clip_results.csv"), index=False)

    save_metrics(metrics + [summarize("CLIP cosine", clip_df)])

    merged = hist_df.rename(columns={"top5": "top5_hist", "hit": "hit_hist", "first_correct_rank": "rank_hist"}).merge(
        clip_df[["query_id", "top5", "hit", "first_correct_rank"]].rename(
            columns={"top5": "top5_clip", "hit": "hit_clip", "first_correct_rank": "rank_clip"}),
        on="query_id")
    merged.to_csv(os.path.join(RESULTS_DIR, "evaluation.csv"), index=False)
    print("Đã lưu results/histogram_results.csv, clip_results.csv, evaluation.csv")


if __name__ == "__main__":
    main()
