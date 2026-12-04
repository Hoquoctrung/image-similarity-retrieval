"""Demo với một ảnh bất kỳ: in và vẽ Top-5 của HSV Histogram và CLIP.

Chạy từ thư mục gốc dự án:
    python src/demo.py đường_dẫn_ảnh.jpg
    python src/demo.py dataset/images/img_01.jpg --show     # --show: mở cửa sổ ảnh
Ảnh kết quả lưu ở results/demo_<tên ảnh>.png. Nếu ảnh nằm trong dataset/images thì chính nó bị loại khỏi kết quả.
"""
import argparse
import os

from clip_embedding import build_clip_gallery, topk_clip
from histogram import build_hsv_gallery
from retrieval import topk_hsv

IMG_DIR = os.path.join("dataset", "images")


def plot(query_path, rows, out_path, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    n = max(len(top) for _, top in rows) + 1
    fig, axes = plt.subplots(len(rows), n, figsize=(2.6 * n, 2.9 * len(rows)), squeeze=False)
    for i, (name, top) in enumerate(rows):
        paths = [query_path] + [os.path.join(IMG_DIR, f"{t}.jpg") for t in top]
        labels = [f"{name}: truy vấn"] + [f"#{j + 1} {t}" for j, t in enumerate(top)]
        for j in range(n):
            ax = axes[i][j]
            ax.axis("off")
            if j < len(paths):
                ax.imshow(Image.open(paths[j]))
                ax.set_title(labels[j], fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    if show:
        plt.show()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args(argv)

    in_set = os.path.abspath(os.path.dirname(args.image)) == os.path.abspath(IMG_DIR)
    q_id = os.path.splitext(os.path.basename(args.image))[0] if in_set else None

    ids, hsv_feats = build_hsv_gallery(IMG_DIR)
    hsv_top = topk_hsv(args.image, q_id, ids, hsv_feats, k=args.k, metric="correlation")
    c_ids, c_feats = build_clip_gallery(IMG_DIR)
    clip_top = topk_clip(args.image, q_id, c_ids, c_feats, k=args.k)

    print("HSV  :", hsv_top)
    print("CLIP :", clip_top)
    out = os.path.join("results", f"demo_{os.path.splitext(os.path.basename(args.image))[0]}.png")
    plot(args.image, [("HSV", hsv_top), ("CLIP", clip_top)], out, show=args.show)
    print("Đã lưu", out)


if __name__ == "__main__":
    main()
