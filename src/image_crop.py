"""Tiện ích cắt ảnh / khoanh vùng hình chữ nhật (ROI) dùng chung cho Streamlit và demo CLI."""
import base64
import io
from typing import Tuple

from PIL import Image, ImageDraw, ImageOps

MIN_CROP_PX = 8
FULL_BOX = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}


def load_rgb_image(image_path: str) -> Image.Image:
    """Mở ảnh RGB và tự xoay đúng chiều theo EXIF (hữu ích với ảnh chụp điện thoại)."""
    with Image.open(image_path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def clamp_pixel_coords(rect: dict | None, width: int, height: int) -> Tuple[int, int, int, int] | None:
    """Kiểm tra và giới hạn tọa độ pixel {x1, y1, x2, y2} trong kích thước ảnh."""
    if not isinstance(rect, dict) or width <= 0 or height <= 0:
        return None
    try:
        x1 = int(round(float(rect["x1"])))
        y1 = int(round(float(rect["y1"])))
        x2 = int(round(float(rect["x2"])))
        y2 = int(round(float(rect["y2"])))
    except (KeyError, TypeError, ValueError):
        return None

    left, right = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    top, bottom = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    if right - left < MIN_CROP_PX or bottom - top < MIN_CROP_PX:
        return None
    if left == 0 and top == 0 and right == width and bottom == height:
        return None
    return left, top, right, bottom


def normalize_box(box: dict | None) -> dict:
    """Chuẩn hóa box {x, y, w, h} trong khoảng [0, 1]."""
    if not isinstance(box, dict):
        return dict(FULL_BOX)
    try:
        x = float(box.get("x", 0.0))
        y = float(box.get("y", 0.0))
        w = float(box.get("w", 1.0))
        h = float(box.get("h", 1.0))
    except (TypeError, ValueError):
        return dict(FULL_BOX)

    if w <= 0 or h <= 0:
        return dict(FULL_BOX)

    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))
    if w <= 1e-4 or h <= 1e-4:
        return dict(FULL_BOX)
    return {"x": x, "y": y, "w": w, "h": h}


def box_to_pixel_coords(box: dict, width: int, height: int) -> Tuple[int, int, int, int]:
    """Chuyển box chuẩn hóa {x, y, w, h} sang tọa độ pixel (x1, y1, x2, y2)."""
    b = normalize_box(box)
    x1 = int(round(b["x"] * width))
    y1 = int(round(b["y"] * height))
    x2 = int(round((b["x"] + b["w"]) * width))
    y2 = int(round((b["y"] + b["h"]) * height))

    x1 = max(0, min(width - MIN_CROP_PX, x1)) if width > MIN_CROP_PX else 0
    y1 = max(0, min(height - MIN_CROP_PX, y1)) if height > MIN_CROP_PX else 0
    x2 = max(x1 + min(MIN_CROP_PX, width), min(width, x2))
    y2 = max(y1 + min(MIN_CROP_PX, height), min(height, y2))
    return x1, y1, x2, y2


def pixel_coords_to_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> dict:
    """Chuyển tọa độ pixel (x1, y1, x2, y2) thành box chuẩn hóa {x, y, w, h}."""
    if width <= 0 or height <= 0:
        return dict(FULL_BOX)
    left, right = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    top, bottom = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    if right - left < MIN_CROP_PX or bottom - top < MIN_CROP_PX:
        return dict(FULL_BOX)
    return normalize_box({
        "x": left / width,
        "y": top / height,
        "w": (right - left) / width,
        "h": (bottom - top) / height,
    })


def crop_pil_image(img: Image.Image, box: dict) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Cắt ảnh PIL theo box chuẩn hóa, trả về (ảnh đã cắt, (x1, y1, x2, y2))."""
    coords = box_to_pixel_coords(box, img.width, img.height)
    return img.crop(coords), coords


def parse_crop_arg(crop_str: str, width: int, height: int) -> dict:
    """Đọc chuỗi --crop 'x1,y1,x2,y2' (tỉ lệ 0..1 nếu mọi giá trị <= 1, ngược lại là pixel)."""
    parts = [p.strip() for p in crop_str.split(",")]
    if len(parts) != 4:
        raise ValueError("Tham số --crop phải có dạng 'x1,y1,x2,y2' (ví dụ: 0.2,0.2,0.8,0.8 hoặc 100,80,500,400).")
    vals = [float(p) for p in parts]
    if all(0.0 <= v <= 1.0 for v in vals):
        x1, y1, x2, y2 = vals
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Tọa độ cắt phải thỏa x2 > x1 và y2 > y1.")
        return normalize_box({"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1})

    x1, y1, x2, y2 = (int(round(v)) for v in vals)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Tọa độ pixel phải thỏa x2 > x1 và y2 > y1.")
    return pixel_coords_to_box(x1, y1, x2, y2, width, height)


def draw_box_on_image(img: Image.Image, coords: Tuple[int, int, int, int], color: str = "#ff4b4b") -> Image.Image:
    """Vẽ khung đánh dấu vùng cắt lên bản sao của ảnh gốc để hiển thị đối chiếu."""
    preview = img.copy()
    draw = ImageDraw.Draw(preview)
    stroke = max(3, int(round(min(preview.size) * 0.008)))
    draw.rectangle(coords, outline=color, width=stroke)
    return preview


def image_to_data_url(img: Image.Image, max_side: int = 960, quality: int = 88) -> str:
    """Mã hóa ảnh thành JPEG data URL gọn nhẹ để gửi vào thành phần canvas trình duyệt."""
    thumb = img.copy()
    if max(thumb.size) > max_side:
        thumb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
