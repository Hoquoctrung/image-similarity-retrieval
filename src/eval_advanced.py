import pandas as pd
import os

def parse_ids(id_str):
    if pd.isna(id_str) or not str(id_str).strip():
        return []
    return [x.strip() for x in str(id_str).replace(",", ";").split(";") if x.strip()]

def evaluate_file(path, k=5):
    df = pd.read_csv(path)
    hits = 0
    precisions = []
    reciprocal_ranks = []

    for _, row in df.iterrows():
        gt_ids = set(parse_ids(row["relevant_ids"]))
        pred_ids = parse_ids(row["top5"])[:k]

        if not gt_ids:
            continue

        matched = [i + 1 for i, pid in enumerate(pred_ids) if pid in gt_ids]
        if matched:
            hits += 1

        # P@5: số ảnh đúng trong Top-5 chia cho 5
        precisions.append(len(matched) / k)

        # MRR: nghịch đảo hạng của ảnh đúng đầu tiên (1 / first_correct_rank)
        rank = row.get("first_correct_rank", None)
        if pd.notna(rank) and float(rank) > 0:
            reciprocal_ranks.append(1.0 / float(rank))
        else:
            reciprocal_ranks.append(0.0)

    n = len(precisions)
    if n == 0:
        return 0.0, 0.0, 0.0, 0

    return hits / n, sum(precisions) / n, sum(reciprocal_ranks) / n, n

def main():
    methods = [
        ("HSV Histogram (Correlation)", "results/histogram_results.csv"),
        ("HSV Histogram (Bhattacharyya)", "results/histogram_bhattacharyya_results.csv"),
        ("CLIP Embedding (Cosine)", "results/clip_results.csv"),
    ]

    summary = []
    print("\n=== KẾT QUẢ ĐÁNH GIÁ NÂNG CAO (K=5) ===")
    print(f"{'Phương pháp':<32} | {'Hit@5':<8} | {'P@5':<8} | {'MRR':<8}")
    print("-" * 65)

    for name, path in methods:
        if not os.path.exists(path):
            print(f"[Bỏ qua] Không tìm thấy {path}")
            continue
        hit5, p5, mrr, n = evaluate_file(path, k=5)
        print(f"{name:<32} | {hit5:<8.2f} | {p5:<8.2f} | {mrr:<8.2f}")
        summary.append({
            "Phương pháp": name,
            "Số truy vấn": n,
            "Hit@5": round(hit5, 4),
            "Precision@5": round(p5, 4),
            "MRR": round(mrr, 4)
        })

    out_path = "results/evaluation_advanced.csv"
    pd.DataFrame(summary).to_csv(out_path, index=False, encoding="utf-8-sig")
    print("-" * 65)
    print(f"Đã lưu bảng kết quả mới vào: {out_path}\n")

if __name__ == "__main__":
    main()