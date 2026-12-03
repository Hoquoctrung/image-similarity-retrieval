"""Hàm dùng chung cho cả hai phương pháp: đọc ảnh, đọc truy vấn, xếp hạng, tính Hit@5."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

IMG_DIR = Path("images")
QUERIES_CSV = Path("queries.csv")
EXTS = (".jpg", ".jpeg", ".png", ".webp")


def list_images(img_dir=IMG_DIR):
    """Trả về (ids, files) theo thứ tự tên file. ID = tên file bỏ đuôi, ví dụ img_01."""
    files = sorted(p for p in Path(img_dir).iterdir() if p.suffix.lower() in EXTS)
    return [p.stem for p in files], files


def load_queries(path=QUERIES_CSV):
    """Đọc queries.csv -> {query_id: {"image": id, "relevant": set(id đúng)}}."""
    queries = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = {x.strip() for x in row["relevant_ids"].split("|") if x.strip()}
            queries[row["query_id"]] = {"image": row["query_image"], "relevant": rel}
    return queries


def evaluate(ids, S, queries, k=5):
    """S[i, j] = độ tương tự giữa ảnh i và ảnh j (càng lớn càng giống).
    Loại chính ảnh truy vấn khỏi kết quả. Trả về (rows, số truy vấn trúng)."""
    rows, hits = [], 0
    for qid, q in queries.items():
        qi = ids.index(q["image"])
        sims = np.array(S[qi], dtype=float)
        sims[qi] = -np.inf                       # loại chính ảnh truy vấn
        order = np.argsort(-sims)[: len(ids) - 1]
        ranked = [ids[j] for j in order]
        top = ranked[:k]
        hit = int(bool(set(top) & q["relevant"]))
        first = next((r + 1 for r, t in enumerate(ranked) if t in q["relevant"]), None)
        hits += hit
        rows.append({
            "query_id": qid,
            "query_image": q["image"],
            "relevant_ids": "|".join(sorted(q["relevant"])),
            "top5": "|".join(top),
            "hit": hit,
            "first_correct_rank": first,
        })
    return rows, hits


def save_results(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def top_from_sims(sims, files, query_path=None, k=5):
    """Dùng cho demo ảnh bất kỳ: nếu ảnh truy vấn nằm trong tập thì loại nó ra."""
    sims = np.array(sims, dtype=float)
    if query_path is not None:
        qp = Path(query_path).resolve()
        for j, f in enumerate(files):
            if f.resolve() == qp:
                sims[j] = -np.inf
    return [files[j] for j in np.argsort(-sims)[:k]]


def show_results(query_path, top_paths, title=""):
    import matplotlib.pyplot as plt
    from PIL import Image

    paths = [query_path, *top_paths]
    labels = ["Truy vấn"] + [f"#{i + 1}: {Path(p).stem}" for i, p in enumerate(top_paths)]
    fig, axes = plt.subplots(1, len(paths), figsize=(3 * len(paths), 3))
    for ax, p, lab in zip(axes, paths, labels):
        ax.imshow(Image.open(p))
        ax.set_title(lab, fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    plt.show()


def compare(hist_csv="results_hist.csv", embed_csv="results_embed.csv", out="comparison_table.csv"):
    """Ghép kết quả hai phương pháp thành bảng 10 truy vấn và in Hit@5."""
    a = pd.read_csv(hist_csv).rename(columns={
        "top5": "top5_hist", "hit": "hit_hist", "first_correct_rank": "rank_hist"})
    b = pd.read_csv(embed_csv)[["query_id", "top5", "hit", "first_correct_rank"]].rename(columns={
        "top5": "top5_embed", "hit": "hit_embed", "first_correct_rank": "rank_embed"})
    m = a.merge(b, on="query_id")
    print(f"Hit@5 histogram HSV : {int(m.hit_hist.sum())}/{len(m)}")
    print(f"Hit@5 embedding VLM : {int(m.hit_embed.sum())}/{len(m)}")
    m.to_csv(out, index=False, encoding="utf-8")
    return m
