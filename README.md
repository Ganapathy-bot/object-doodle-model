# Object Doodle Model

Photo → clean black-ink doodles, with two engines:

| Engine | Size | Startup | Best for |
|--------|------|---------|----------|
| **Lite** (default) | ~0 MB extra | Instant | Deploy, demos, CPU, Streamlit Cloud |
| **Pro** | SD 1.5 + LoRA (~2–4 GB) | Slow first load | Higher-quality neural doodles |

## Quick start (Lite — recommended for deploy)

```bash
cd object_doodle_model_export
pip install -r requirements.txt
streamlit run app.py
# or Windows: run_app.bat
```

Open http://localhost:8501 — ready immediately. No model download.

## Pro mode (optional neural model)

```bash
pip install -r requirements-pro.txt
# optional one-time cache of SD 1.5 into ./base_sd15
python download_base_model.py
streamlit run app.py
```

In the sidebar choose **Pro (SD LoRA)** → **Load Pro**.

## App modes

| Tab | What it does |
|-----|----------------|
| **Photo → Doodle** | Upload object photo → ink sketch |
| **Text → Doodle** | Lite: procedural sketch · Pro: neural text-to-doodle |
| **Variation Lab** | Multi-seed batch + contact sheet |
| **Compare Lab** | A/B styles side by side |
| **Gallery** | Session history + export filters |

Styles: Clean Ink · Sketchy · Minimal Line · Bold Marker · Cartoon Icon · Scientific Diagram.

## Python API

### Lite (no torch)

```python
from lite_doodle import LiteDoodleGenerator

gen = LiteDoodleGenerator()
gen.from_image('apple.jpg', style='Clean Ink').save('apple_lite.png')
```

### Pro (SD + LoRA)

```python
from doodle_inference import DoodleGenerator

generator = DoodleGenerator('.')  # this folder
image = generator.from_image('apple.jpg')
image.save('apple_doodle.png')

text_image = generator.from_text(
    'one clean black ink doodle of a microscope, plain white background'
)
text_image.save('microscope_doodle.png')
```

## Files

| File | Role |
|------|------|
| `app.py` | Streamlit UI (Lite default) |
| `lite_doodle.py` | Classical ink engine (deploy-ready) |
| `doodle_inference.py` | Pro `DoodleGenerator` (SD 1.5 + LoRA) |
| `lora_peft.safetensors` | Doodle LoRA weights |
| `conv_in.safetensors` | Trained 8-channel UNet input conv |
| `model_config.json` | Pro base model + defaults |
| `requirements.txt` | Lite deps only |
| `requirements-pro.txt` | Lite + torch/diffusers stack |
| `download_base_model.py` | Cache SD 1.5 into `base_sd15/` |
| `run_app.bat` | Windows launcher |

## Deploy notes

- Use **Lite** on Streamlit Community Cloud / small VMs — install only `requirements.txt`.
- Do **not** commit `base_sd15/` (multi‑GB). Add it to `.gitignore` if you cache locally.
- Pro needs GPU for acceptable speed; CPU works but is slow.
- For a public site: upload validation, rate limits, moderation, auto-delete user images.

## Training note

This export’s LoRA was trained mainly on apple-class pairs (see `training_summary.json`). Pro results vary on other objects; Lite edge-based ink is more subject-agnostic.
