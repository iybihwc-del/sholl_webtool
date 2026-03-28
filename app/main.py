from __future__ import annotations

import base64
from html import escape

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from app.preprocessing import decode_image, preprocess_image
from app.segmentation import segment_image
from app.sholl import run_sholl_analysis

app = FastAPI(
    title="2D Neurite Sholl Analysis",
    description="Classical image-processing workflow for neuronal spheroid Sholl analysis.",
    version="1.0.0",
)


def _encode_grayscale_png(image) -> str:
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Failed to encode grayscale result image.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def _encode_rgb_png(image_rgb: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("Failed to encode RGB result image.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def _encode_mask_png(mask: np.ndarray) -> str:
    mask_u8 = (mask.astype(np.uint8) * 255) if mask.dtype != np.uint8 else mask
    return _encode_grayscale_png(mask_u8)


def _decode_embedded_upload(image_base64: str) -> bytes:
    try:
        return base64.b64decode(image_base64.encode("utf-8"), validate=True)
    except Exception as exc:
        raise ValueError("Failed to decode the preserved uploaded image.") from exc


def _coerce_center_inside_mask(mask: np.ndarray, point_xy: tuple[int, int]) -> tuple[int, int]:
    if not mask.any():
        return point_xy

    x = int(np.clip(point_xy[0], 0, mask.shape[1] - 1))
    y = int(np.clip(point_xy[1], 0, mask.shape[0] - 1))
    if mask[y, x]:
        return x, y

    points_yx = np.argwhere(mask)
    nearest_index = int(np.argmin((points_yx[:, 0] - y) ** 2 + (points_yx[:, 1] - x) ** 2))
    nearest_y, nearest_x = points_yx[nearest_index]
    return int(nearest_x), int(nearest_y)


def _form_state(
    *,
    radius_step_px: int = 20,
    max_radius_px: int | None = None,
    min_neurite_size: int = 24,
    neurite_threshold_level: float = 1.0,
    core_threshold_level: float = 0.85,
    core_compactness: float = 0.45,
    prune_branch_length: int = 4,
    use_largest_central_component_only: bool = False,
    center_override_enabled: bool = False,
    center_x: int | None = None,
    center_y: int | None = None,
    image_base64: str = "",
    image_filename: str = "",
) -> dict[str, object]:
    return {
        "radius_step_px": radius_step_px,
        "max_radius_px": max_radius_px,
        "min_neurite_size": min_neurite_size,
        "neurite_threshold_level": neurite_threshold_level,
        "core_threshold_level": core_threshold_level,
        "core_compactness": core_compactness,
        "prune_branch_length": prune_branch_length,
        "use_largest_central_component_only": use_largest_central_component_only,
        "center_override_enabled": center_override_enabled,
        "center_x": center_x,
        "center_y": center_y,
        "image_base64": image_base64,
        "image_filename": image_filename,
    }


def _value_attr(value: object | None) -> str:
    return escape("" if value is None else str(value))


def _checked_attr(value: bool) -> str:
    return " checked" if value else ""


def _page(
    result_html: str = "",
    error_message: str = "",
    form_state: dict[str, object] | None = None,
    debug_html: str = "",
) -> str:
    form_state = form_state or _form_state()
    error_block = (
        f'<section class="panel error">{escape(error_message)}</section>' if error_message else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>2D Neurite Sholl Analysis</title>
  <style>
    :root {{
      --bg: #f4efe7;
      --paper: #fffdfa;
      --ink: #1a1f1d;
      --muted: #5f675f;
      --accent: #0f766e;
      --accent-soft: #d7efe9;
      --warn: #b42318;
      --border: #d6d0c7;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Tahoma, sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top right, rgba(15,118,110,0.12), transparent 32%),
        linear-gradient(180deg, #f8f5ef 0%, var(--bg) 100%);
    }}
    .wrap {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 18px 40px;
    }}
    .hero {{
      display: grid;
      gap: 12px;
      margin-bottom: 22px;
    }}
    h1 {{
      margin: 0;
      font-size: clamp(1.9rem, 2.8vw, 3rem);
      letter-spacing: -0.03em;
    }}
    p {{
      margin: 0;
      color: var(--muted);
      line-height: 1.55;
    }}
    .layout {{
      display: grid;
      grid-template-columns: minmax(280px, 340px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }}
    .panel {{
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 10px 28px rgba(34, 31, 26, 0.06);
    }}
    .error {{
      margin-bottom: 18px;
      color: var(--warn);
      border-color: rgba(180, 35, 24, 0.25);
      background: #fff1ef;
    }}
    label {{
      display: block;
      margin: 14px 0 6px;
      font-weight: 600;
    }}
    input, button {{
      width: 100%;
      border-radius: 12px;
      border: 1px solid var(--border);
      padding: 12px 14px;
      font-size: 0.98rem;
      background: white;
    }}
    button {{
      margin-top: 16px;
      border: 0;
      cursor: pointer;
      color: white;
      background: linear-gradient(135deg, #0f766e 0%, #155e75 100%);
      font-weight: 700;
    }}
    .hint {{
      margin-top: 12px;
      font-size: 0.92rem;
    }}
    .checkbox-row {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-top: 14px;
    }}
    .checkbox-row label {{
      margin: 0;
    }}
    .checkbox-row input {{
      width: auto;
      margin: 0;
      padding: 0;
    }}
    .results {{
      display: grid;
      gap: 18px;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
    }}
    .stat {{
      padding: 14px;
      border-radius: 14px;
      background: var(--accent-soft);
    }}
    .stat strong {{
      display: block;
      font-size: 1.3rem;
      margin-top: 6px;
    }}
    .gallery {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 16px;
    }}
    figure {{
      margin: 0;
      display: grid;
      gap: 8px;
    }}
    img {{
      width: 100%;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: white;
    }}
    .interactive-image {{
      cursor: crosshair;
    }}
    .center-readout {{
      margin-top: 10px;
      font-size: 0.92rem;
      color: var(--muted);
    }}
    .debug-panel pre {{
      margin: 0;
      overflow-x: auto;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 0.9rem;
      line-height: 1.45;
    }}
    figcaption {{
      color: var(--muted);
      font-size: 0.92rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.95rem;
    }}
    th, td {{
      padding: 10px 8px;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }}
    @media (max-width: 860px) {{
      .layout {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main class="wrap">
    <section class="hero">
      <h1>2D Neurite Sholl Analysis</h1>
      <p>Upload a neuronal spheroid image first, then run a fully classical pipeline: preprocessing, morphology-based segmentation, skeletonization, and ring intersection counting.</p>
    </section>
    {error_block}
    <section class="layout">
      <form class="panel" action="/analyze" method="post" enctype="multipart/form-data">
        <h2>Upload Image</h2>
        <p>Select a fluorescence or brightfield image containing a neuronal spheroid with extending neurites.</p>
        <label for="image">Image file</label>
        <input id="image" name="image" type="file" accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp" />
        <label for="radius_step_px">Radius step (pixels)</label>
        <input id="radius_step_px" name="radius_step_px" type="number" min="2" value="{_value_attr(form_state['radius_step_px'])}" required />
        <label for="max_radius_px">Max radius (pixels, optional)</label>
        <input id="max_radius_px" name="max_radius_px" type="number" min="10" value="{_value_attr(form_state['max_radius_px'])}" placeholder="Auto-detect if left blank" />
        <label for="min_neurite_size">Min neurite size (pixels)</label>
        <input id="min_neurite_size" name="min_neurite_size" type="number" min="1" value="{_value_attr(form_state['min_neurite_size'])}" required />
        <label for="neurite_threshold_level">Neurite threshold</label>
        <input id="neurite_threshold_level" name="neurite_threshold_level" type="number" min="0.1" max="3" step="0.05" value="{_value_attr(form_state['neurite_threshold_level'])}" required />
        <label for="core_threshold_level">Core threshold</label>
        <input id="core_threshold_level" name="core_threshold_level" type="number" min="0.1" max="3" step="0.05" value="{_value_attr(form_state['core_threshold_level'])}" required />
        <label for="core_compactness">Core compactness</label>
        <input id="core_compactness" name="core_compactness" type="number" min="0" max="1" step="0.05" value="{_value_attr(form_state['core_compactness'])}" required />
        <label for="prune_branch_length">Prune branch length</label>
        <input id="prune_branch_length" name="prune_branch_length" type="number" min="0" value="{_value_attr(form_state['prune_branch_length'])}" required />
        <div class="checkbox-row">
          <input id="use_largest_central_component_only" name="use_largest_central_component_only" type="checkbox" value="true"{_checked_attr(bool(form_state['use_largest_central_component_only']))} />
          <label for="use_largest_central_component_only">Use largest central component only</label>
        </div>
        <div class="checkbox-row">
          <input id="center_override_enabled" name="center_override_enabled" type="checkbox" value="true"{_checked_attr(bool(form_state['center_override_enabled']))} />
          <label for="center_override_enabled">Center override</label>
        </div>
        <label for="center_x">Center X (optional)</label>
        <input id="center_x" name="center_x" type="number" min="0" value="{_value_attr(form_state['center_x'])}" placeholder="Use detected center if blank" />
        <label for="center_y">Center Y (optional)</label>
        <input id="center_y" name="center_y" type="number" min="0" value="{_value_attr(form_state['center_y'])}" placeholder="Use detected center if blank" />
        <input id="image_base64" name="image_base64" type="hidden" value="{_value_attr(form_state['image_base64'])}" />
        <input id="image_filename" name="image_filename" type="hidden" value="{_value_attr(form_state['image_filename'])}" />
        <button type="submit">Run Analysis</button>
        <p class="hint">Health check endpoint: <code>/api/status</code></p>
        <p class="hint">After the first run, click the original or overlay image to place a manual center and rerun without re-uploading.</p>
      </form>
      <section class="results">{result_html or '<div class="panel"><p>No analysis run yet.</p></div>'}{debug_html}</section>
    </section>
  </main>
  <script>
    (() => {{
      const form = document.querySelector('form[action="/analyze"]');
      const fileInput = document.getElementById('image');
      const base64Input = document.getElementById('image_base64');
      const filenameInput = document.getElementById('image_filename');
      const centerOverride = document.getElementById('center_override_enabled');
      const centerX = document.getElementById('center_x');
      const centerY = document.getElementById('center_y');
      const centerReadout = document.getElementById('manual-center-readout');

      if (fileInput && base64Input && filenameInput) {{
        fileInput.addEventListener('change', async (event) => {{
          const file = event.target.files && event.target.files[0];
          if (!file) {{
            base64Input.value = '';
            filenameInput.value = '';
            return;
          }}
          const dataUrl = await new Promise((resolve, reject) => {{
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = () => reject(new Error('Failed to read selected file.'));
            reader.readAsDataURL(file);
          }});
          if (typeof dataUrl === 'string') {{
            const commaIndex = dataUrl.indexOf(',');
            base64Input.value = commaIndex >= 0 ? dataUrl.slice(commaIndex + 1) : '';
            filenameInput.value = file.name || '';
          }}
        }});
      }}

      const interactiveImages = document.querySelectorAll('[data-center-picker="true"]');
      interactiveImages.forEach((image) => {{
        image.addEventListener('click', (event) => {{
          const rect = image.getBoundingClientRect();
          const scaleX = image.naturalWidth / rect.width;
          const scaleY = image.naturalHeight / rect.height;
          const x = Math.max(0, Math.min(image.naturalWidth - 1, Math.round((event.clientX - rect.left) * scaleX)));
          const y = Math.max(0, Math.min(image.naturalHeight - 1, Math.round((event.clientY - rect.top) * scaleY)));
          centerOverride.checked = true;
          centerX.value = String(x);
          centerY.value = String(y);
          if (centerReadout) {{
            centerReadout.textContent = `Manual center selected: (${{x}}, ${{y}}). Submit to rerun the analysis.`;
          }}
          if (!base64Input.value && image.dataset.imageBase64) {{
            base64Input.value = image.dataset.imageBase64;
          }}
          if (!filenameInput.value && image.dataset.imageFilename) {{
            filenameInput.value = image.dataset.imageFilename;
          }}
        }});
      }});

      if (form) {{
        form.addEventListener('submit', () => {{
          fileInput.required = !base64Input.value;
          if (centerOverride.checked && centerReadout) {{
            centerReadout.textContent = centerX.value && centerY.value
              ? `Manual center selected: (${{centerX.value}}, ${{centerY.value}}).`
              : 'Manual center override is enabled.';
          }}
        }});
      }}
    }})();
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def home() -> str:
    return _page(form_state=_form_state())


@app.get("/api/status")
async def api_status() -> JSONResponse:
    return JSONResponse({"message": "Sholl analysis app is running"})


@app.post("/analyze", response_class=HTMLResponse)
async def analyze_image(
    image: UploadFile | None = File(default=None),
    radius_step_px: int = Form(20),
    max_radius_px: int | None = Form(default=None),
    min_neurite_size: int = Form(24),
    neurite_threshold_level: float = Form(1.0),
    core_threshold_level: float = Form(0.85),
    core_compactness: float = Form(0.45),
    prune_branch_length: int = Form(4),
    use_largest_central_component_only: str | None = Form(default=None),
    center_override_enabled: str | None = Form(default=None),
    center_x: int | None = Form(default=None),
    center_y: int | None = Form(default=None),
    image_base64: str | None = Form(default=None),
    image_filename: str | None = Form(default=None),
) -> str:
    submitted_form_state = _form_state(
        radius_step_px=radius_step_px,
        max_radius_px=max_radius_px,
        min_neurite_size=min_neurite_size,
        neurite_threshold_level=neurite_threshold_level,
        core_threshold_level=core_threshold_level,
        core_compactness=core_compactness,
        prune_branch_length=prune_branch_length,
        use_largest_central_component_only=bool(use_largest_central_component_only),
        center_override_enabled=bool(center_override_enabled),
        center_x=center_x,
        center_y=center_y,
        image_base64=image_base64 or "",
        image_filename=image_filename or "",
    )
    try:
        file_bytes = b""
        display_filename = image_filename or "uploaded image"
        if image is not None:
            file_bytes = await image.read()
            if file_bytes:
                display_filename = image.filename or display_filename
                image_base64 = base64.b64encode(file_bytes).decode("utf-8")
                submitted_form_state["image_base64"] = image_base64
                submitted_form_state["image_filename"] = display_filename

        if not file_bytes and image_base64:
            file_bytes = _decode_embedded_upload(image_base64)

        if not file_bytes:
            raise ValueError("Upload an image before running analysis.")

        debug_payload = {
            "image_field_present": image is not None,
            "uploaded_filename": image.filename if image is not None else None,
            "resolved_display_filename": display_filename,
            "radius_step_px": radius_step_px,
            "max_radius_px": max_radius_px,
            "min_neurite_size": min_neurite_size,
            "neurite_threshold_level": neurite_threshold_level,
            "core_threshold_level": core_threshold_level,
            "core_compactness": core_compactness,
            "prune_branch_length": prune_branch_length,
            "use_largest_central_component_only": bool(use_largest_central_component_only),
            "center_override_enabled": bool(center_override_enabled),
            "center_x": center_x,
            "center_y": center_y,
            "image_base64_present": bool(image_base64),
            "image_base64_length": len(image_base64 or ""),
            "image_filename_hidden": image_filename,
        }
        debug_html = (
            '<section class="panel debug-panel"><h2>Backend Received Parameters</h2>'
            f'<pre>{escape(str(debug_payload))}</pre></section>'
        )

        preprocessed = preprocess_image(decode_image(file_bytes))
        segmentation = segment_image(
            preprocessed.enhanced,
            neurite_threshold_level=neurite_threshold_level,
            core_threshold_level=core_threshold_level,
            core_compactness=core_compactness,
            min_neurite_size=min_neurite_size,
            prune_branch_length=prune_branch_length,
            use_largest_central_component_only=bool(use_largest_central_component_only),
        )
        auto_center_xy = segmentation.auto_center_xy
        manual_center_xy: tuple[int, int] | None = None
        center_xy = auto_center_xy
        if center_override_enabled:
            if center_x is None or center_y is None:
                raise ValueError("Center override is enabled, but center X/Y were not both provided.")
            manual_center_xy = _coerce_center_inside_mask(segmentation.spheroid_mask, (center_x, center_y))
            center_xy = manual_center_xy

        sholl_result = run_sholl_analysis(
            original_rgb=preprocessed.original_rgb,
            neurite_mask=segmentation.neurite_mask,
            skeleton_mask=segmentation.skeleton_mask,
            spheroid_mask=segmentation.spheroid_mask,
            center_xy=center_xy,
            auto_center_xy=auto_center_xy,
            radius_step_px=radius_step_px,
            start_radius_px=max(radius_step_px, int(round(segmentation.spheroid_radius_px))),
            max_radius_px=max_radius_px,
            manual_center_xy=manual_center_xy,
        )

        rows = "".join(
            f"<tr><td>{radius}</td><td>{count}</td></tr>"
            for radius, count in zip(sholl_result.radii_px, sholl_result.intersections)
        )

        center_x_display, center_y_display = center_xy
        auto_center_x, auto_center_y = auto_center_xy
        core_warning_html = (
            f'<p style="margin-top:12px;color:#b42318;font-weight:600;">{escape(segmentation.core_area_warning)}</p>'
            if segmentation.core_area_warning
            else ""
        )
        manual_center_html = (
            f'<div class="stat">Manual center<strong>({manual_center_xy[0]}, {manual_center_xy[1]})</strong></div>'
            if manual_center_xy is not None
            else '<div class="stat">Manual center<strong>Not set</strong></div>'
        )
        original_image_base64 = _encode_rgb_png(preprocessed.original_rgb)
        result_html = f"""
        <section class="panel">
          <h2>Analysis Summary</h2>
          <div class="stats">
            <div class="stat">Uploaded file<strong>{escape(display_filename)}</strong></div>
            <div class="stat">Auto center<strong>({auto_center_x}, {auto_center_y})</strong></div>
            <div class="stat">Analysis center<strong>({center_x_display}, {center_y_display})</strong></div>
            {manual_center_html}
            <div class="stat">Spheroid radius<strong>{segmentation.spheroid_radius_px:.1f} px</strong></div>
            <div class="stat">Core / foreground<strong>{segmentation.core_area_ratio:.1%}</strong></div>
            <div class="stat">Peak intersections<strong>{sholl_result.peak_intersections}</strong></div>
            <div class="stat">Critical radius<strong>{sholl_result.critical_radius_px if sholl_result.critical_radius_px is not None else "N/A"} px</strong></div>
            <div class="stat">Total intersections<strong>{sholl_result.total_intersections}</strong></div>
          </div>
          {core_warning_html}
        </section>
        <section class="panel">
          <h2>Images</h2>
          <div class="gallery">
            <figure>
              <img class="interactive-image" data-center-picker="true" data-image-base64="{escape(image_base64 or "")}" data-image-filename="{escape(display_filename)}" alt="Original image" src="data:image/png;base64,{original_image_base64}" />
              <figcaption>Original uploaded image. Click to set a manual center, then rerun.</figcaption>
            </figure>
            <figure>
              <img alt="Core mask" src="data:image/png;base64,{_encode_mask_png(segmentation.spheroid_mask)}" />
              <figcaption>Compact central core after distance/opening filtering and compactness scoring.</figcaption>
            </figure>
            <figure>
              <img alt="Neurite mask" src="data:image/png;base64,{_encode_mask_png(segmentation.neurite_mask)}" />
              <figcaption>Full foreground with only the compact core removed, preserving proximal neurites.</figcaption>
            </figure>
            <figure>
              <img alt="Skeleton" src="data:image/png;base64,{_encode_mask_png(segmentation.skeleton_mask)}" />
              <figcaption>Thin skeleton with configurable branch pruning used for intersection counting only.</figcaption>
            </figure>
            <figure>
              <img class="interactive-image" data-center-picker="true" data-image-base64="{escape(image_base64 or "")}" data-image-filename="{escape(display_filename)}" alt="Neurite and ring overlay" src="data:image/png;base64,{sholl_result.overlay_base64}" />
              <figcaption>Final overlay with core, neurites, skeleton, rings, auto center, and manual center marker if set. Click to set a manual center.</figcaption>
            </figure>
            <figure>
              <img alt="Sholl plot" src="data:image/png;base64,{sholl_result.plot_base64}" />
              <figcaption>Intersections counted at each concentric radius.</figcaption>
            </figure>
          </div>
          <p id="manual-center-readout" class="center-readout">{escape(f"Manual center selected: ({manual_center_xy[0]}, {manual_center_xy[1]})." if manual_center_xy is not None else "Click the original image or overlay to place a manual center.")}</p>
        </section>
        <section class="panel">
          <h2>Intersections Table</h2>
          <table>
            <thead>
              <tr><th>Radius (px)</th><th>Intersections</th></tr>
            </thead>
            <tbody>{rows}</tbody>
          </table>
        </section>
        """
        return _page(result_html=result_html, form_state=submitted_form_state, debug_html=debug_html)
    except Exception as exc:
        debug_payload = {
            "image_field_present": image is not None,
            "uploaded_filename": image.filename if image is not None else None,
            "radius_step_px": radius_step_px,
            "max_radius_px": max_radius_px,
            "min_neurite_size": min_neurite_size,
            "neurite_threshold_level": neurite_threshold_level,
            "core_threshold_level": core_threshold_level,
            "core_compactness": core_compactness,
            "prune_branch_length": prune_branch_length,
            "use_largest_central_component_only": bool(use_largest_central_component_only),
            "center_override_enabled": bool(center_override_enabled),
            "center_x": center_x,
            "center_y": center_y,
            "image_base64_present": bool(image_base64),
            "image_base64_length": len(image_base64 or ""),
            "image_filename_hidden": image_filename,
        }
        debug_html = (
            '<section class="panel debug-panel"><h2>Backend Received Parameters</h2>'
            f'<pre>{escape(str(debug_payload))}</pre></section>'
        )
        return _page(
            error_message=str(exc),
            form_state=submitted_form_state,
            debug_html=debug_html,
        )
