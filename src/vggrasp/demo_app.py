"""Gradio UI. Calls the API when VG_API_URL is set, otherwise scores in-process."""

from __future__ import annotations

import base64
import io
import os

import gradio as gr
import httpx
import numpy as np
from PIL import Image

from vggrasp.config import repo_root


def _decode_overlay(payload: dict) -> Image.Image:
    raw = base64.b64decode(payload["overlay_png_base64"])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _grasp_text(payload: dict) -> str:
    grasp = payload.get("grasp")
    if not grasp:
        return f"No grasp. Segments: {payload.get('n_segments', 0)}."
    pos = ", ".join(f"{v:.3f}" for v in grasp["position_m"])
    return (
        f"method {payload['method']}\n"
        f"position m: {pos}\n"
        f"jaw rad: {grasp['jaw_angle_rad']:.3f}\n"
        f"width m: {grasp['width_m']:.3f}\n"
        f"quality: {grasp['quality']:.3f}\n"
        f"segments: {payload['n_segments']}"
    )


def _predict(depth_file, rgb, method, camera):
    if depth_file is None:
        return None, "Upload a float32 .npy depth buffer, or use the example."
    url = os.environ.get("VG_API_URL")
    if url:
        files = {"depth": open(depth_file, "rb")}
        data = {"method": method, "camera": camera}
        if rgb is not None:
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            files["rgb"] = ("rgb.png", buf.getvalue(), "image/png")
        response = httpx.post(f"{url.rstrip('/')}/predict", files=files, data=data, timeout=60)
        if response.status_code != 200:
            return None, response.text
        payload = response.json()
    else:
        from vggrasp.api import PredictError, predict_arrays

        depth = np.load(depth_file)
        try:
            payload = predict_arrays(depth, None if rgb is None else rgb, method, camera)
        except PredictError as exc:
            return None, exc.detail
    return _decode_overlay(payload), _grasp_text(payload)


def build_demo():
    example = repo_root() / "examples" / "overhead_depth.npy"
    rgb_example = repo_root() / "examples" / "overhead_rgb.png"
    examples = []
    if example.exists():
        examples.append(
            [
                str(example),
                str(rgb_example) if rgb_example.exists() else None,
                "antipodal",
                "overhead",
            ]
        )
    with gr.Blocks(title="Vision-guided grasp") as demo:
        gr.Markdown(
            "Depth in, a top-down grasp out. The overlay is the jaw. "
            "This does not run the robot unless you use `make demo`."
        )
        with gr.Row():
            depth = gr.File(label="Depth buffer (.npy float32, HxW)", file_types=[".npy", ".npz"])
            rgb = gr.Image(label="RGB (optional)", type="numpy")
        with gr.Row():
            method = gr.Radio(["centroid", "antipodal", "learned"], value="antipodal", label="Method")
            camera = gr.Radio(["overhead", "angled"], value="overhead", label="Camera preset")
        button = gr.Button("Predict")
        out_image = gr.Image(label="Overlay")
        out_text = gr.Textbox(label="Grasp", lines=6)
        button.click(_predict, [depth, rgb, method, camera], [out_image, out_text])
        if examples:
            gr.Examples(examples=examples, inputs=[depth, rgb, method, camera])
    return demo
