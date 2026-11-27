"""Gradio entry point. Also the app file a Hugging Face Space would use."""

from __future__ import annotations

import os

from vggrasp.demo_app import build_demo


def main() -> None:
    demo = build_demo()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860"))),
    )


if __name__ == "__main__":
    main()
