"""Chạy cả hai phương pháp từ dòng lệnh (từ thư mục gốc của dự án):

    python -m src.run_experiments                 # histogram + CLIP, lưu results/*.csv
    python -m src.run_experiments --skip-clip     # chỉ histogram (không cần torch)
    python -m src.run_experiments --model google/siglip2-base-patch16-224
"""
import argparse

from . import clip_embedding, histogram
from .evaluation import compare, evaluate, save_results
from .retrieval import list_images, load_queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=clip_embedding.DEFAULT_MODEL)
    ap.add_argument("--skip-clip", action="store_true")
    args = ap.parse_args()

    ids, files = list_images()
    queries = load_queries()
    assert len(ids) == 50, f"Cần đúng 50 ảnh trong dataset/images/ (hiện có {len(ids)})"

    H = histogram.extract_features(files)
    rows, hits = evaluate(ids, histogram.similarity_matrix(H), queries)
    save_results(rows, "histogram_results.csv")
    print(f"Hit@5 histogram HSV = {hits}/{len(queries)}")
    if args.skip_clip:
        return

    model, processor, device = clip_embedding.load_model(args.model)
    F = clip_embedding.encode_images(files, model, processor, device)
    rows, hits = evaluate(ids, clip_embedding.similarity_matrix(F), queries)
    save_results(rows, "clip_results.csv")
    print(f"Hit@5 {args.model} = {hits}/{len(queries)}")
    compare()


if __name__ == "__main__":
    main()
