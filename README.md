# Hệ thống Truy vấn Ảnh Tương đồng (Image Similarity Retrieval)

Đồ án môn học **CS232**: Xây dựng và so sánh hiệu quả truy vấn ảnh tương đồng (Top-5 Retrieval) giữa phương pháp đặc trưng thị giác truyền thống (**HSV Color Histogram**) và mô hình ngôn ngữ – thị giác hiện đại (**VLM / CLIP**) trên tập dữ liệu 50 ảnh hoạt động gia đình (10 nhóm chủ đề).

## 1. Thành viên nhóm & Phân công
* **Hồ Quốc Trung**: Thu thập 25 ảnh nhóm 1–5 (`img_01.jpg` – `img_25.jpg`), xây dựng pipeline trích xuất đặc trưng CLIP (`src/clip_embedding.py`), viết demo và quay video báo cáo.
* **Đạt**: Thu thập 25 ảnh nhóm 6–10 (`img_26.jpg` – `img_50.jpg`), hoàn thiện `dataset/metadata.csv`, xây dựng pipeline trích xuất đặc trưng HSV Histogram (`src/histogram.py`), hàm truy vấn (`src/retrieval.py`), hàm đánh giá Hit@5 (`src/evaluation.py`) và tài liệu `README.md`.

## 2. Cấu trúc thư mục
```text
image-similarity-retrieval/
├── dataset/
│   ├── images/              # 50 ảnh gốc định dạng .jpg (img_01.jpg -> img_50.jpg)
│   ├── metadata.csv         # Thông tin phân nhóm, đường dẫn nguồn (URL) và giấy phép
│   └── queries.csv          # Danh sách 10 ảnh truy vấn và nhãn đúng (ground truth)
├── src/
│   ├── histogram.py         # Trích xuất đặc trưng HSV Color Histogram (8x8x8 bins, chuẩn hóa L1)
│   ├── clip_embedding.py    # Trích xuất đặc trưng embedding từ mô hình CLIP
│   ├── retrieval.py         # Tìm kiếm Top-5 ảnh tương đồng (loại bỏ chính ảnh truy vấn)
│   └── evaluation.py        # Tính chỉ số đánh giá Hit@5 trên tập 10 truy vấn
├── requirements.txt         # Danh sách thư viện Python cần thiết
└── README.md                # Tài liệu hướng dẫn cài đặt, chạy thực nghiệm và báo cáo kết quả
```

## 3. Hướng dẫn cài đặt & Cách chạy

### Bước 1: Clone repository và di chuyển vào thư mục dự án
```bash
git clone https://github.com/Hoquoctrung/image-similarity-retrieval.git
cd image-similarity-retrieval
```

### Bước 2: Cài đặt thư viện cần thiết
```bash
pip install -r requirements.txt
```

### Bước 3: Chạy trích xuất đặc trưng & Đánh giá truy vấn
* **Chạy đánh giá phương pháp HSV Color Histogram (tính Top-5 và Hit@5):**
  ```bash
  python src/evaluation.py
  ```
* **Chạy trích xuất đặc trưng & đánh giá phương pháp VLM / CLIP:**
  ```bash
  python src/clip_embedding.py
  ```

## 4. Phương pháp thực hiện
1. **HSV Color Histogram (`src/histogram.py`)**: Chuyển ảnh từ không gian màu BGR sang HSV, lượng tử hóa thành `8 × 8 × 8 = 512` bins, chuẩn hóa vector theo chuẩn **L1** và đo độ tương đồng bằng khoảng cách **Correlation** / **Bhattacharyya**.
2. **CLIP Embedding (`src/clip_embedding.py`)**: Sử dụng mô hình `open_clip` để trích xuất vector biểu diễn ngữ nghĩa của ảnh và đo độ tương đồng Cosine.
3. **Độ đo đánh giá (`src/evaluation.py`)**: Sử dụng **Hit@5** (tỷ lệ truy vấn có ít nhất 1 ảnh cùng nhóm chủ đề xuất hiện trong Top-5 kết quả trả về, sau khi đã loại bỏ chính ảnh truy vấn).

## 5. Bảng 10 ảnh truy vấn (Queries)

| STT | Query ID | Nhóm chủ đề | Tập ảnh cùng nhóm (Relevant IDs) |
| :---: | :--- | :--- | :--- |
| 1 | `img_01` *(Chờ cập nhật)* | Nhóm 1 *(Chờ cập nhật)* | `img_02; img_03; img_04; img_05` |
| 2 | `img_06` *(Chờ cập nhật)* | Nhóm 2 *(Chờ cập nhật)* | `img_07; img_08; img_09; img_10` |
| 3 | `img_11` *(Chờ cập nhật)* | Nhóm 3 *(Chờ cập nhật)* | `img_12; img_13; img_14; img_15` |
| 4 | `img_16` *(Chờ cập nhật)* | Nhóm 4 *(Chờ cập nhật)* | `img_17; img_18; img_19; img_20` |
| 5 | `img_21` *(Chờ cập nhật)* | Nhóm 5 *(Chờ cập nhật)* | `img_22; img_23; img_24; img_25` |
| 6 | `img_26` | Nhóm 6: Đọc sách cho trẻ | `img_27; img_28; img_29; img_30` |
| 7 | `img_31` | Nhóm 7: Làm vườn / trồng cây | `img_32; img_33; img_34; img_35` |
| 8 | `img_36` | Nhóm 8: Dọn dẹp nhà cửa | `img_37; img_38; img_39; img_40` |
| 9 | `img_41` | Nhóm 9: Tiệc sinh nhật / thổi nến | `img_42; img_43; img_44; img_45` |
| 10 | `img_46` | Nhóm 10: Đi dạo / đạp xe / chơi công viên | `img_47; img_48; img_49; img_50` |

## 6. Kết quả thực nghiệm & Nhận xét *(Cập nhật sau khi ghép đủ 50 ảnh)*

| Phương pháp | Độ đo tương đồng | Hit@5 | Số truy vấn đạt (Hits / 10) |
| :--- | :--- | :---: | :---: |
| HSV Color Histogram (`8x8x8`) | Correlation | *Chờ cập nhật* | *Chờ cập nhật* |
| VLM / CLIP Embedding | Cosine Similarity | *Chờ cập nhật* | *Chờ cập nhật* |

* **Ca truy vấn tốt:** *(Cập nhật sau khi chạy đủ 50 ảnh)*
* **Ca truy vấn hạn chế:** *(Cập nhật sau khi chạy đủ 50 ảnh)*