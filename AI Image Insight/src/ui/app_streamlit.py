# src/ui/app_streamlit.py
from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, List

import requests
import streamlit as st
from PIL import Image


API_BASE = os.getenv("AI_IMAGE_API_BASE_URL", "http://localhost:8000")


# ------------------------------------------------------
# Helpers
# ------------------------------------------------------

def _post_image(endpoint: str, file) -> Dict[str, Any]:
    url = f"{API_BASE}{endpoint}"
    files = {"image": (file.name, file.getvalue(), file.type)}
    resp = requests.post(url, files=files, timeout=60)
    resp.raise_for_status()
    return resp.json()


def _decode_base64_image(b64_str: str) -> Image.Image:
    data = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(data)).convert("RGB")


# ------------------------------------------------------
# Pages
# ------------------------------------------------------

def page_classify() -> None:
    st.header("🧠 Image Classification + Grad-CAM")

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    show_gradcam = st.checkbox("Show Grad-CAM explanation", value=True)

    if uploaded is not None:
        st.image(uploaded, caption="Uploaded image", use_column_width=True)

        if st.button("Run classification", type="primary"):
            with st.spinner("Calling /classify ..."):
                cls_result = _post_image("/classify", uploaded)

            st.success(f"Prediction: **{cls_result['label']}**  (p = {cls_result['prob']:.4f})")

            if show_gradcam:
                with st.spinner("Calling /explain ..."):
                    exp_result = _post_image("/explain", uploaded)

                heatmap_img = _decode_base64_image(exp_result["heatmap_b64"])
                st.subheader("Grad-CAM heatmap")
                st.image(heatmap_img, use_column_width=True)


def _draw_boxes_on_image(img: Image.Image, boxes: List[Dict[str, Any]]) -> Image.Image:
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(img)
    for box in boxes:
        x1, y1, x2, y2 = box["box"]
        label = box["label"]
        score = box["score"]
        text = f"{label} {score:.2f}"

        # rectangle
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)

        # text background
        tw, th = draw.textsize(text)
        draw.rectangle([x1, y1 - th - 2, x1 + tw + 4, y1], fill="lime")
        draw.text((x1 + 2, y1 - th - 2), text, fill="black")

    return img


def page_detect() -> None:
    st.header("🎯 Object Detection (YOLO)")

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        orig_img = Image.open(uploaded).convert("RGB")
        st.image(orig_img, caption="Uploaded image", use_column_width=True)

        if st.button("Run detection", type="primary"):
            with st.spinner("Calling /detect ..."):
                det_result = _post_image("/detect", uploaded)

            boxes = det_result.get("boxes", [])
            st.write(f"Found **{len(boxes)}** objects")

            if boxes:
                img_copy = orig_img.copy()
                img_with_boxes = _draw_boxes_on_image(img_copy, boxes)
                st.image(img_with_boxes, caption="Detections", use_column_width=True)

                st.json(det_result)


def page_metrics() -> None:
    st.header("📊 API Metrics")

    if st.button("Refresh metrics"):
        pass  # just re-run

    try:
        resp = requests.get(f"{API_BASE}/metrics", timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:  # noqa: BLE001
        st.error(f"Failed to fetch metrics: {e}")
        return

    st.subheader("Summary")
    st.write(f"Total requests: **{data['total_requests']}**")
    st.write(f"Average latency: **{data['avg_latency_ms']:.2f} ms**")

    st.subheader("Requests by endpoint")
    st.json(data["by_endpoint"])

    st.subheader("Average latency by endpoint (ms)")
    st.json(data["avg_latency_by_endpoint_ms"])


# ------------------------------------------------------
# Main
# ------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="AI Image Insights",
        page_icon="🖼️",
        layout="wide",
    )

    st.sidebar.title("AI Image Insights")
    page = st.sidebar.radio(
        "Navigate",
        ("Classify", "Detect", "Metrics"),
    )

    if page == "Classify":
        page_classify()
    elif page == "Detect":
        page_detect()
    elif page == "Metrics":
        page_metrics()


if __name__ == "__main__":
    main()
