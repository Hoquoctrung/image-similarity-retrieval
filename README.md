# Hệ thống Truy vấn Ảnh Tương đồng (Image Similarity Retrieval)

Đồ án môn học **CS232** (Tính toán đa phương tiện): xây dựng và so sánh hiệu quả truy vấn ảnh tương đồng (Top-5) giữa phương pháp đặc trưng truyền thống (**HSV Color Histogram**) và mô hình ngôn ngữ – thị giác (**VLM / CLIP**) trên tập 50 ảnh hoạt động gia đình (10 nhóm).

**Bài toán:** cho một ảnh sinh hoạt gia đình, tìm 5 ảnh có cùng hoạt động chính. Hai ảnh tương tự nếu cùng một hoạt động, bất kể người, màu sắc hay bối cảnh. Mỗi ảnh chỉ thuộc một nhóm; ảnh mơ hồ bị loại.

## 1. Thành viên nhóm & Phân công
* **Hồ Quốc Trung**: thu thập 25 ảnh nhóm 1–5 (`img_01` – `img_25`), pipeline CLIP (`src/clip_embedding.py`), notebook thí nghiệm, demo và quay video báo cáo.
* **Đạt**: thu thập 25 ảnh nhóm 6–10 (`img_26` – `img_50`), hoàn thiện `dataset/metadata.csv`, pipeline HSV Histogram (`src/histogram.py`), kiểm tra bài nộp (ZIP).
* **Chung**: `src/retrieval.py`, `src/evaluation.py`, `README.md`, rà nhãn chéo và chốt 10 truy vấn.

## 2. Cấu trúc thư mục
```text
image-similarity-retrieval/
├── dataset/
│   ├── images/                 # 50 ảnh gốc (img_01 -> img_50)
│   ├── queries/
│   │   └── queries.csv         # 10 truy vấn và ID ảnh đúng (ghi trước khi chạy)
│   └── metadata.csv            # nhóm hoạt động, nguồn (URL) và giấy phép từng ảnh
├── notebooks/
│   └── experiments.ipynb       # chạy toàn bộ thí nghiệm + demo ảnh bất kỳ
├── src/
│   ├── histogram.py            # HSV Color Histogram (8x8x8 bin, chuẩn hóa L1)
│   ├── clip_embedding.py       # embedding CLIP (chuẩn hóa L2)
│   ├── retrieval.py            # đọc dữ liệu, loại ảnh truy vấn, hiển thị top-5
│   ├── evaluation.py           # tính Hit@5, lưu kết quả, bảng so sánh
│   └── run_experiments.py      # chạy cả hai phương pháp từ dòng lệnh
├── results/
│   ├── histogram_results.csv
│   ├── clip_results.csv
│   └── evaluation.csv          # bảng 10 truy vấn ghép hai phương pháp
├── requirements.txt
└── README.md
```

## 3. Cài đặt & Cách chạy
```bash
git clone https://github.com/Hoquoctrung/image-similarity-retrieval.git
cd image-similarity-retrieval
pip install -r requirements.txt
```

Cách 1: mở `notebooks/experiments.ipynb` (VS Code hoặc Jupyter), chọn đúng Python kernel, chạy từng cell từ trên xuống.

Cách 2: dòng lệnh, chạy từ thư mục gốc:
```bash
python -m src.run_experiments              # histogram + CLIP, lưu vào results/
python -m src.run_experiments --skip-clip  # chỉ histogram
```
Lần đầu chạy CLIP cần mạng để tải mô hình.

## 4. Phương pháp
1. **HSV Color Histogram** (`src/histogram.py`): chuyển ảnh sang HSV, histogram 3 chiều `8 × 8 × 8 = 512` bin, chuẩn hóa L1; độ tương tự là hệ số **Bhattacharyya** `BC = Σ√(p·q)` (càng gần 1 càng giống).
2. **CLIP Embedding** (`src/clip_embedding.py`): mô hình `openai/clip-vit-base-patch32` qua thư viện `transformers`, vector ảnh chuẩn hóa L2, độ tương tự **cosine**.
3. **Đánh giá** (`src/evaluation.py`): **Hit@5** = số truy vấn có ít nhất 1 ảnh đúng trong 5 kết quả đầu, trên 10 truy vấn. Chính ảnh truy vấn bị loại khỏi kết quả. Ngoài ra ghi thứ hạng của ảnh đúng đầu tiên (`first_correct_rank`).

## 5. Bảng 10 truy vấn

| STT | Query ID | Ảnh truy vấn | Nhóm hoạt động | ID ảnh đúng |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `q01` | `img_01` | 1: Nấu ăn chung trong bếp | `img_02; img_03; img_04; img_05` |
| 2 | `q02` | `img_06` | 2: Ăn cơm quanh bàn | `img_07; img_08; img_09; img_10` |
| 3 | `q03` | `img_11` | 3: Trang trí Giáng sinh | `img_12; img_13; img_14; img_15` |
| 4 | `q04` | `img_16` | 4: Xem TV / phim cùng nhau | `img_17; img_18; img_19; img_20` |
| 5 | `q05` | `img_21` | 5: Chơi board game / bài | `img_22; img_23; img_24; img_25` |
| 6 | `q06` | `img_26` | 6: Đọc sách cho trẻ | `img_27; img_28; img_29; img_30` |
| 7 | `q07` | `img_31` | 7: Làm vườn / trồng cây | `img_32; img_33; img_34; img_35` |
| 8 | `q08` | `img_36` | 8: Dọn dẹp nhà cửa | `img_37; img_38; img_39; img_40` |
| 9 | `q09` | `img_41` | 9: Tiệc sinh nhật / thổi nến | `img_42; img_43; img_44; img_45` |
| 10 | `q10` | `img_46` | 10: Đi dạo / đạp xe / chơi công viên | `img_47; img_48; img_49; img_50` |

## 6. Kết quả thực nghiệm & Nhận xét *(cập nhật sau khi chạy đủ 50 ảnh)*

| Phương pháp | Độ đo | Hit@5 | Số truy vấn đạt (/10) |
| :--- | :--- | :---: | :---: |
| HSV Color Histogram (`8x8x8`) | Bhattacharyya | *Chờ cập nhật* | *Chờ cập nhật* |
| CLIP Embedding | Cosine | *Chờ cập nhật* | *Chờ cập nhật* |

* **Ca truy vấn tốt:** *(cập nhật sau khi chạy)*
* **Ca truy vấn hạn chế:** *(cập nhật sau khi chạy)*

## 7. Nguồn ảnh
Xem `dataset/metadata.csv` (URL nguồn và giấy phép từng ảnh).
