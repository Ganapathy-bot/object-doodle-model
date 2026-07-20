"""
One-time download of SD 1.5 into ./base_sd15 for fast local app loads.

  python download_base_model.py
  python download_base_model.py --token hf_xxx
"""

from __future__ import annotations

import argparse
from pathlib import Path

from doodle_inference import ensure_base_model


def main():
    parser = argparse.ArgumentParser(description="Cache SD 1.5 next to the doodle LoRA export.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Folder containing model_config.json / LoRA weights",
    )
    parser.add_argument("--token", default=None, help="Optional Hugging Face token")
    args = parser.parse_args()

    def progress(msg: str, frac: float):
        print(f"[{frac:5.0%}] {msg}")

    path = ensure_base_model(args.model_dir, hf_token=args.token, progress=progress)
    print(f"\nReady: {path}")
    print("Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
