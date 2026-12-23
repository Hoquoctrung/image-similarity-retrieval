"""Interactive freeform rectangle selector using Streamlit v2 bidirectional component."""
import streamlit as st

_HTML = """
<div class="rect-root">
  <div class="rect-stage">
    <canvas class="rect-canvas" aria-label="Kéo để khoanh vùng hình chữ nhật tự do trên ảnh"></canvas>
  </div>
  <div class="rect-footer">
    <span class="rect-hint">Nhấn giữ và kéo để khoanh vùng hình chữ nhật · Kéo lại bất kỳ lúc nào để chọn vùng mới</span>
    <div class="rect-actions">
      <span class="rect-info" aria-live="polite"></span>
      <button type="button" class="rect-btn" data-action="reset">Toàn ảnh</button>
    </div>
  </div>
</div>
"""

_CSS = """
.rect-root {
  display: flex;
  flex-direction: column;
  gap: 8px;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
  color: var(--st-text-color, #1f2937);
  width: 100%;
  box-sizing: border-box;
}

.rect-stage {
  position: relative;
  width: 100%;
  display: flex;
  justify-content: center;
  align-items: center;
  background: var(--st-secondary-background-color, #f3f4f6);
  border: 1px solid rgba(128, 128, 128, 0.25);
  border-radius: 8px;
  padding: 4px;
  box-sizing: border-box;
}

.rect-canvas {
  display: block;
  touch-action: none;
  user-select: none;
  -webkit-user-select: none;
  cursor: crosshair;
  border-radius: 4px;
}

.rect-footer {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
}

.rect-hint {
  opacity: 0.78;
}

.rect-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.rect-info {
  font-variant-numeric: tabular-nums;
  font-weight: 500;
  opacity: 0.9;
}

.rect-btn {
  appearance: none;
  border: 1px solid rgba(128, 128, 128, 0.35);
  background: var(--st-secondary-background-color, #f3f4f6);
  color: var(--st-text-color, #1f2937);
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: border-color 0.15s ease, opacity 0.15s ease;
}

.rect-btn:hover:not(:disabled) {
  border-color: var(--st-primary-color, #ff4b4b);
}

.rect-btn:disabled {
  opacity: 0.45;
  cursor: default;
}
"""

_JS = r"""
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  if (!data || !data.imageUrl) return;

  const stage = parentElement.querySelector(".rect-stage");
  const canvas = parentElement.querySelector(".rect-canvas");
  const infoEl = parentElement.querySelector(".rect-info");
  const resetBtn = parentElement.querySelector('[data-action="reset"]');
  if (!stage || !canvas) return;

  const ctx = canvas.getContext("2d");
  const origW = Math.max(1, Number(data.origWidth) || 1);
  const origH = Math.max(1, Number(data.origHeight) || 1);
  const maxDisplayH = Math.max(240, Number(data.maxHeight) || 460);
  const MIN_BOX_PX = 10;

  const store = (parentElement.__rectStore ||= {
    imageId: null,
    imageUrl: null,
    img: null,
    box: null, // null = full image; otherwise { x1, y1, x2, y2 } in original pixel coords
  });

  if (store.imageId !== data.imageId) {
    store.imageId = data.imageId;
    store.box = null;
  }

  if (!store.img || store.imageUrl !== data.imageUrl) {
    const nextImg = new Image();
    nextImg.decoding = "async";
    store.img = nextImg;
    store.imageUrl = data.imageUrl;
  }
  const img = store.img;

  let cssW = 400;
  let cssH = 300;
  let imgReady = false;
  let dragging = false;
  let activePointerId = null;
  let startPx = null;
  let draftBox = null;

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  function fitCanvas() {
    const availW = Math.max(200, Math.floor((stage.clientWidth || 600) - 8));
    const aspect = origW / origH;
    let w = availW;
    let h = w / aspect;
    if (h > maxDisplayH) {
      h = maxDisplayH;
      w = h * aspect;
    }
    cssW = Math.max(120, Math.round(w));
    cssH = Math.max(90, Math.round(h));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function pointerToOrigPx(e) {
    const rect = canvas.getBoundingClientRect();
    const nx = clamp((e.clientX - rect.left) / (rect.width || cssW), 0, 1);
    const ny = clamp((e.clientY - rect.top) / (rect.height || cssH), 0, 1);
    return {
      x: Math.round(nx * origW),
      y: Math.round(ny * origH),
    };
  }

  function makeBox(a, b) {
    const x1 = clamp(Math.min(a.x, b.x), 0, origW);
    const y1 = clamp(Math.min(a.y, b.y), 0, origH);
    const x2 = clamp(Math.max(a.x, b.x), 0, origW);
    const y2 = clamp(Math.max(a.y, b.y), 0, origH);
    return { x1, y1, x2, y2 };
  }

  function boxToCanvas(b) {
    return {
      x: (b.x1 / origW) * cssW,
      y: (b.y1 / origH) * cssH,
      w: ((b.x2 - b.x1) / origW) * cssW,
      h: ((b.y2 - b.y1) / origH) * cssH,
    };
  }

  function updateStatus() {
    const active = dragging ? draftBox : store.box;
    if (resetBtn) resetBtn.disabled = store.box === null;
    if (!infoEl) return;
    if (!active) {
      infoEl.textContent = `Toàn ảnh (${origW}×${origH} px)`;
      return;
    }
    const w = active.x2 - active.x1;
    const h = active.y2 - active.y1;
    const areaPct = Math.round(((w * h) / (origW * origH)) * 100);
    infoEl.textContent = `(${active.x1}, ${active.y1}) → (${active.x2}, ${active.y2}) · ${w}×${h} px (${areaPct}%)`;
  }

  function render() {
    if (!imgReady) return;
    ctx.clearRect(0, 0, cssW, cssH);
    ctx.drawImage(img, 0, 0, cssW, cssH);

    const active = dragging ? draftBox : store.box;
    if (active && active.x2 > active.x1 && active.y2 > active.y1) {
      const r = boxToCanvas(active);

      ctx.fillStyle = "rgba(0, 0, 0, 0.48)";
      ctx.beginPath();
      ctx.rect(0, 0, cssW, cssH);
      ctx.rect(r.x, r.y, r.w, r.h);
      ctx.fill("evenodd");

      ctx.save();
      ctx.strokeStyle = "rgba(0, 0, 0, 0.45)";
      ctx.lineWidth = 4;
      ctx.strokeRect(r.x, r.y, r.w, r.h);

      ctx.strokeStyle = "#ff4b4b";
      ctx.lineWidth = 2;
      ctx.strokeRect(r.x, r.y, r.w, r.h);
      ctx.restore();
    }

    updateStatus();
  }

  function emitBox(box) {
    if (!box) {
      setStateValue("rect", null);
      return;
    }
    setStateValue("rect", {
      x1: box.x1,
      y1: box.y1,
      x2: box.x2,
      y2: box.y2,
    });
  }

  const onPointerDown = (e) => {
    if (!imgReady || (e.pointerType === "mouse" && e.button !== 0)) return;
    e.preventDefault();
    startPx = pointerToOrigPx(e);
    draftBox = makeBox(startPx, startPx);
    dragging = true;
    activePointerId = e.pointerId;
    canvas.setPointerCapture(e.pointerId);
    render();
  };

  const onPointerMove = (e) => {
    if (!dragging || e.pointerId !== activePointerId) return;
    e.preventDefault();
    draftBox = makeBox(startPx, pointerToOrigPx(e));
    render();
  };

  const finishDrag = (e, cancelled = false) => {
    if (!dragging || e.pointerId !== activePointerId) return;
    if (canvas.hasPointerCapture(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }
    const finalBox = draftBox;
    dragging = false;
    activePointerId = null;
    startPx = null;
    draftBox = null;

    if (!cancelled && finalBox) {
      const dispW = ((finalBox.x2 - finalBox.x1) / origW) * cssW;
      const dispH = ((finalBox.y2 - finalBox.y1) / origH) * cssH;
      if (dispW >= MIN_BOX_PX && dispH >= MIN_BOX_PX) {
        store.box = finalBox;
        render();
        emitBox(store.box);
        return;
      }
    }
    render();
  };

  const onPointerUp = (e) => finishDrag(e, false);
  const onPointerCancel = (e) => finishDrag(e, true);

  const onResetClick = () => {
    if (store.box === null) return;
    store.box = null;
    draftBox = null;
    render();
    emitBox(null);
  };

  const resizeObserver = new ResizeObserver(() => {
    if (!imgReady) return;
    fitCanvas();
    render();
  });

  const handleLoad = () => {
    imgReady = true;
    fitCanvas();
    render();
  };

  if (img.complete && img.naturalWidth > 0) {
    handleLoad();
  } else {
    img.onload = handleLoad;
    if (img.src !== data.imageUrl) {
      img.src = data.imageUrl;
    }
  }

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerCancel);
  if (resetBtn) resetBtn.addEventListener("click", onResetClick);
  resizeObserver.observe(stage);

  return () => {
    resizeObserver.disconnect();
    canvas.removeEventListener("pointerdown", onPointerDown);
    canvas.removeEventListener("pointermove", onPointerMove);
    canvas.removeEventListener("pointerup", onPointerUp);
    canvas.removeEventListener("pointercancel", onPointerCancel);
    if (resetBtn) resetBtn.removeEventListener("click", onResetClick);
  };
}
"""

_RECT_SELECTOR = st.components.v2.component(
    "freeform_rect_selector",
    html=_HTML,
    css=_CSS,
    js=_JS,
    isolate_styles=True,
)


def rect_selector(
    image_id: str,
    image_url: str,
    orig_width: int,
    orig_height: int,
    key: str,
    max_height: int = 460,
) -> dict | None:
    """Mount freeform rectangle selector and return {x1, y1, x2, y2} in pixel coords or None."""
    result = _RECT_SELECTOR(
        key=key,
        data={
            "imageId": image_id,
            "imageUrl": image_url,
            "origWidth": orig_width,
            "origHeight": orig_height,
            "maxHeight": max_height,
        },
        default={"rect": None},
        on_rect_change=lambda: None,
    )
    rect = getattr(result, "rect", None) if result is not None else None
    if isinstance(rect, dict):
        return rect
    return None
