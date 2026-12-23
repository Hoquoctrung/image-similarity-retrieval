# Hệ thống Truy vấn Ảnh Tương đồng (Image Similarity Retrieval)

Đồ án môn học **CS232** (Tính toán đa phương tiện): xây dựng và so sánh hiệu quả truy vấn ảnh tương đồng (Top-5) giữa phương pháp đặc trưng truyền thống (**HSV Color Histogram**) và mô hình ngôn ngữ – thị giác (**VLM / CLIP**) trên tập 50 ảnh hoạt động gia đình (10 nhóm).

**Bài toán:** Cho một ảnh sinh hoạt gia đình, tìm 5 ảnh có cùng hoạt động chính. Hai ảnh tương tự nếu cùng một hoạt động, bất kể người, màu sắc hay bối cảnh. Mỗi ảnh chỉ thuộc một nhóm; ảnh mơ hồ bị loại.

## 1. Thành viên nhóm & Phân công

- **Hồ Quốc Trung**: thu thập 25 ảnh nhóm 1–5 (`img_01` – `img_25`), pipeline CLIP (`src/clip_embedding.py`), chạy thí nghiệm (`src/run_all.py`), demo (`src/demo.py`) và quay video báo cáo.
- **Nguyễn Quốc Đạt**: thu thập 25 ảnh nhóm 6–10 (`img_26` – `img_50`), hoàn thiện `dataset/metadata.csv`, pipeline HSV Histogram (`src/histogram.py`), truy vấn (`src/retrieval.py`), hàm Hit@5 (`src/evaluation.py`), kiểm tra bài nộp (ZIP).
- **Huỳnh Mai Hải Đăng**: thành viên nhóm.
- **Chung**: rà nhãn chéo, chốt 10 truy vấn, README.

## 2. Cấu trúc thư mục

```text
image-similarity-retrieval/
├── dataset/
│   ├── images/              # 50 ảnh gốc .jpg (img_01 -> img_50)
│   ├── queries/queries.csv  # 10 truy vấn và ID ảnh đúng (ghi trước khi chạy)
│   └── metadata.csv         # nhóm hoạt động, nguồn (URL), giấy phép từng ảnh
├── src/
│   ├── histogram.py         # HSV Color Histogram (8x8x8 bin, chuẩn hóa L1)
│   ├── clip_embedding.py    # embedding CLIP (chuẩn hóa L2), Top-K theo cosine
│   ├── retrieval.py         # Top-K bằng HSV, loại chính ảnh truy vấn
│   ├── evaluation.py        # hàm tính Hit@5
│   ├── run_all.py           # chạy cả hai phương pháp trên 10 truy vấn
│   └── demo.py              # demo với ảnh bất kỳ
├── results/                 # histogram_results.csv, clip_results.csv, evaluation.csv
├── requirements.txt
└── README.md
```

## 3. Cài đặt & Cách chạy

```bash
git clone https://github.com/Hoquoctrung/image-similarity-retrieval.git
cd image-similarity-retrieval
pip install -r requirements.txt
```

Chạy từ thư mục gốc của dự án:

```bash
python src/run_all.py                 # HSV + CLIP trên 10 truy vấn, lưu vào results/
python src/run_all.py --skip-clip     # chỉ HSV
streamlit run app/streamlit_app.py    # giao diện web
python src/demo.py duong_dan_anh.jpg  # Top-5 của cả hai phương pháp cho một ảnh bất kỳ
```

Lần đầu chạy CLIP cần mạng để tải mô hình.

## 4. Phương pháp

1. **HSV Color Histogram** (`src/histogram.py`): chuyển ảnh từ BGR sang HSV (OpenCV), histogram 3 chiều `8 × 8 × 8 = 512` bin, chuẩn hóa **L1**. Độ tương đồng chính là **Correlation**; chạy thêm **Bhattacharyya** để so sánh.
2. **CLIP Embedding** (`src/clip_embedding.py`): mô hình `openai/clip-vit-base-patch32` qua thư viện `transformers`, vector ảnh chuẩn hóa **L2**, độ tương đồng **cosine**.
3. **Đánh giá** (`src/evaluation.py`, `src/run_all.py`): **Hit@5** = số truy vấn có ít nhất 1 ảnh đúng trong 5 kết quả đầu, trên 10 truy vấn. Chính ảnh truy vấn bị loại khỏi kết quả. Ngoài ra ghi thứ hạng của ảnh đúng đầu tiên (`first_correct_rank`).

## 5. Bảng 10 truy vấn

| STT | Query ID | Nhóm hoạt động                       | ID ảnh đúng                      |
| :-: | :------- | :----------------------------------- | :------------------------------- |
|  1  | `img_01` | 1: Nấu ăn chung trong bếp            | `img_02; img_03; img_04; img_05` |
|  2  | `img_06` | 2: Ăn cơm quanh bàn                  | `img_07; img_08; img_09; img_10` |
|  3  | `img_11` | 3: Trang trí Giáng sinh              | `img_12; img_13; img_14; img_15` |
|  4  | `img_16` | 4: Xem TV / phim cùng nhau           | `img_17; img_18; img_19; img_20` |
|  5  | `img_21` | 5: Chơi board game / bài             | `img_22; img_23; img_24; img_25` |
|  6  | `img_26` | 6: Đọc sách cho trẻ                  | `img_27; img_28; img_29; img_30` |
|  7  | `img_31` | 7: Làm vườn / trồng cây              | `img_32; img_33; img_34; img_35` |
|  8  | `img_36` | 8: Dọn dẹp nhà cửa                   | `img_37; img_38; img_39; img_40` |
|  9  | `img_41` | 9: Tiệc sinh nhật / thổi nến         | `img_42; img_43; img_44; img_45` |
| 10  | `img_46` | 10: Đi dạo / đạp xe / chơi công viên | `img_47; img_48; img_49; img_50` |

## 6. Kết quả thực nghiệm & Nhận xét

| Phương pháp                   | Độ đo         | Hit@5 | 
| :---------------------------- | :------------ | :---: | 
| HSV Color Histogram (`8x8x8`) | Correlation   | 4/10  |
| HSV Color Histogram (`8x8x8`) | Bhattacharyya | 4/10  |
| CLIP Embedding                | Cosine        | 8/10  |

| Phương pháp       | Precision@5 | Recall@5 | MRR  |
| :---------------- | :---------: | :------: | :--: |
| HSV Correlation   |    0,14     |   0,18   | 0,25 |
| CLIP Cosine       |    0,50     |   0,63   | 0,78 |

Mỗi truy vấn có 4 ảnh đúng nên Precision@5 tối đa là 0,8.

- **Nhận xét chung:** HSV đạt Hit@5 = 4/10 với cả hai độ đo, xấp xỉ mức chọn ngẫu nhiên (~3,6/10), hạng trung vị của ảnh đúng đầu tiên là 10, không tốt hơn chọn ngẫu nhiên (~8). Histogram chỉ mô tả phân bố màu, không phản ánh hoạt động của người trong ảnh. CLIP đạt 8/10, ảnh đúng đứng hạng 1 ở 7/10 truy vấn, vì embedding mã hóa ngữ nghĩa cảnh và vật thể. Với 10 truy vấn, mỗi truy vấn chiếm 10% nên kết quả chỉ mang tính tham khảo.
- **Ca truy vấn tốt:** img_31 (làm vườn). CLIP trả về 4 ảnh đúng ở bốn vị trí đầu (img_33, img_32, img_35, img_34); HSV trả về toàn ảnh nhóm khác và phải xuống hạng 24 mới gặp ảnh đúng.
- **Ca truy vấn hạn chế:** img_06 (ăn cơm quanh bàn). Top-5 của CLIP có 4/5 ảnh thuộc nhóm tiệc sinh nhật; ảnh đúng đầu tiên đứng hạng 6, sát ngưỡng top-5. Hai nhóm cùng có bàn ăn, thức ăn và người ngồi quanh bàn; dấu hiệu phân biệt (bánh kem, nến, đồ trang trí) chiếm phần nhỏ của ảnh nên embedding toàn ảnh dễ nhầm. HSV cũng thất bại (hạng 17).
- **Hạn chế dữ liệu:** `img_06` thuộc nhóm ăn cơm nhưng có nón sinh nhật và bóng bay, nên dễ lẫn với nhóm tiệc sinh nhật.
- **Hướng cải thiện:** kết hợp truy vấn văn bản (ví dụ "birthday cake") hoặc đặc trưng theo vùng ảnh.

## 7. Nguồn ảnh

Xem `dataset/metadata.csv` (URL nguồn và giấy phép từng ảnh).
