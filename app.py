"""
Inkscape Studio — creative Streamlit UI for the Object Doodle model.
Turn photos (or text prompts) into clean black-ink doodles.
"""

from __future__ import annotations

import io
import os
import random
import time
from pathlib import Path

# Windows: avoid OpenMP double-init crash if Pro (torch) is ever loaded.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from lite_doodle import LiteDoodleGenerator

# ---------------------------------------------------------------------------
# Page config & theme
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Inkscape Studio · Object Doodles",
    page_icon="✏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_DIR = Path(__file__).resolve().parent


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes")


def _lite_only_flag() -> bool:
    """Hide Pro engine on free hosts. Env LITE_ONLY=1 or Streamlit secret LITE_ONLY."""
    if _truthy(os.environ.get("LITE_ONLY", "")):
        return True
    try:
        return _truthy(st.secrets.get("LITE_ONLY", False))
    except Exception:
        return False


# Deploy flag: Docker sets LITE_ONLY=1; Streamlit Cloud can use Secrets → LITE_ONLY = true
LITE_ONLY = _lite_only_flag()

# Creative style presets — each tweaks prompt + guidance defaults
STYLE_PRESETS = {
    "Clean Ink": {
        "emoji": "✒️",
        "desc": "Crisp black linework on pure white — the classic doodle look.",
        "prompt_suffix": "one clean black ink doodle, preserve shape and distinctive features, centred on a plain white background, no extra objects, no text",
        "negative": "multiple objects, extra objects, collage, pattern, text, letters, labels, logo, watermark, frame, border, clutter, scenery, photorealistic, coloured background, shading, gray fill",
        "text_gs": 7.0,
        "image_gs": 1.5,
        "steps": 30,
    },
    "Sketchy": {
        "emoji": "✏️",
        "desc": "Loose hand-drawn energy — imperfect lines, playful character.",
        "prompt_suffix": "one loose hand-drawn black ink sketch doodle, slightly imperfect lines, casual pen strokes, preserve shape, plain white background",
        "negative": "photorealistic, colour, multiple objects, text, watermark, dense hatching, filled black areas, scenery",
        "text_gs": 6.5,
        "image_gs": 1.3,
        "steps": 28,
    },
    "Minimal Line": {
        "emoji": "➖",
        "desc": "Ultra-simple outline — fewer strokes, maximum clarity.",
        "prompt_suffix": "one minimal continuous black line doodle, ultra simple outline, single stroke feel, preserve silhouette, plain white background",
        "negative": "shading, hatching, dense detail, colour, text, multiple objects, photorealistic, clutter",
        "text_gs": 7.5,
        "image_gs": 1.4,
        "steps": 30,
    },
    "Bold Marker": {
        "emoji": "🖊️",
        "desc": "Thick confident strokes like a fat marker pen.",
        "prompt_suffix": "one bold black marker pen doodle, thick confident strokes, high contrast ink, preserve shape, plain white background",
        "negative": "thin lines, grey, colour, text, multiple objects, photorealistic, soft edges, watercolour",
        "text_gs": 7.0,
        "image_gs": 1.6,
        "steps": 32,
    },
    "Cartoon Icon": {
        "emoji": "🎨",
        "desc": "Cute simplified icon — great for stickers and badges.",
        "prompt_suffix": "one cute simplified cartoon black ink doodle icon, rounded friendly shapes, clear silhouette, plain white background, no text",
        "negative": "photorealistic, complex detail, colour, text, multiple objects, scary, cluttered background",
        "text_gs": 7.0,
        "image_gs": 1.4,
        "steps": 30,
    },
    "Scientific Diagram": {
        "emoji": "🔬",
        "desc": "Technical illustration vibe — clean, diagram-like lines.",
        "prompt_suffix": "one clean technical black ink diagram doodle, precise lines, scientific illustration style, centred object, plain white background, no labels",
        "negative": "text, labels, numbers, colour, multiple objects, photorealistic, decorative flourishes, clutter",
        "text_gs": 7.5,
        "image_gs": 1.5,
        "steps": 32,
    },
}

TEXT_IDEAS = [
    "one clean black ink doodle of a steaming coffee mug, plain white background",
    "one clean black ink doodle of a vintage bicycle, plain white background",
    "one clean black ink doodle of a cat wearing sunglasses, plain white background",
    "one clean black ink doodle of a microscope, plain white background",
    "one clean black ink doodle of a rocket ship, plain white background",
    "one clean black ink doodle of a slice of pizza, plain white background",
    "one clean black ink doodle of a mountain with a tiny cabin, plain white background",
    "one clean black ink doodle of headphones, plain white background",
    "one clean black ink doodle of a happy cactus in a pot, plain white background",
    "one clean black ink doodle of an open book with a bookmark, plain white background",
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
  font-family: 'Space Grotesk', system-ui, sans-serif;
}

.block-container {
  padding-top: 1.5rem;
  padding-bottom: 3rem;
  max-width: 1200px;
}

/* Hero */
.hero {
  background: linear-gradient(135deg, #0f0f12 0%, #1a1a24 45%, #2a1840 100%);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 24px;
  padding: 2rem 2.25rem;
  margin-bottom: 1.5rem;
  position: relative;
  overflow: hidden;
  box-shadow: 0 20px 50px rgba(0,0,0,0.35);
}
.hero::before {
  content: '';
  position: absolute;
  inset: -40% auto auto 60%;
  width: 320px; height: 320px;
  background: radial-gradient(circle, rgba(168,85,247,0.35), transparent 70%);
  pointer-events: none;
}
.hero h1 {
  color: #fafafa;
  font-size: 2.15rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  margin: 0 0 0.35rem 0;
}
.hero p {
  color: rgba(250,250,250,0.72);
  font-size: 1.05rem;
  margin: 0;
  max-width: 40rem;
  line-height: 1.5;
}
.hero .tag {
  display: inline-block;
  background: rgba(168,85,247,0.2);
  color: #e9d5ff;
  border: 1px solid rgba(168,85,247,0.35);
  border-radius: 999px;
  padding: 0.2rem 0.75rem;
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  margin-bottom: 0.85rem;
}

/* Cards */
.card {
  background: linear-gradient(180deg, #16161c 0%, #121218 100%);
  border: 1px solid rgba(255,255,255,0.07);
  border-radius: 16px;
  padding: 1.1rem 1.25rem;
  margin-bottom: 0.75rem;
}
.card h3 {
  margin: 0 0 0.35rem 0;
  font-size: 1rem;
  color: #f4f4f5;
}
.card p {
  margin: 0;
  color: #a1a1aa;
  font-size: 0.88rem;
  line-height: 1.45;
}

/* Style chips look */
.style-chip {
  display: inline-block;
  padding: 0.35rem 0.7rem;
  border-radius: 10px;
  background: #1f1f28;
  border: 1px solid rgba(255,255,255,0.08);
  margin: 0.15rem;
  font-size: 0.85rem;
}

/* Status pills */
.pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.35rem 0.75rem;
  border-radius: 999px;
  font-size: 0.8rem;
  font-weight: 500;
}
.pill-ok { background: rgba(34,197,94,0.15); color: #86efac; border: 1px solid rgba(34,197,94,0.3); }
.pill-warn { background: rgba(234,179,8,0.15); color: #fde047; border: 1px solid rgba(234,179,8,0.3); }
.pill-info { background: rgba(59,130,246,0.15); color: #93c5fd; border: 1px solid rgba(59,130,246,0.3); }

/* Gallery */
.gallery-caption {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  color: #71717a;
  text-align: center;
  margin-top: 0.35rem;
}

/* Hide default Streamlit chrome a bit */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Buttons */
.stButton > button {
  border-radius: 12px !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em;
  transition: transform 0.12s ease, box-shadow 0.12s ease !important;
}
.stButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 8px 20px rgba(124,58,237,0.25) !important;
}
.stDownloadButton > button {
  border-radius: 12px !important;
  font-weight: 600 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.35rem;
  background: transparent;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 10px;
  padding: 0.5rem 1rem;
  font-weight: 600;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0c0c10 0%, #12121a 100%);
  border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 1.5rem;
}

/* File uploader */
[data-testid="stFileUploader"] {
  border-radius: 14px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_checkerboard(size: int = 512, cell: int = 24) -> Image.Image:
    """Soft notebook-paper style placeholder."""
    img = Image.new("RGB", (size, size), "#fafaf9")
    draw = ImageDraw.Draw(img)
    for y in range(0, size, cell):
        for x in range(0, size, cell):
            if (x // cell + y // cell) % 2 == 0:
                draw.rectangle([x, y, x + cell, y + cell], fill="#f0f0ee")
    # faint dots like sketch paper
    for _ in range(80):
        x, y = random.randint(0, size - 1), random.randint(0, size - 1)
        draw.point((x, y), fill="#e4e4e0")
    return img


def _side_by_side(left: Image.Image, right: Image.Image, gap: int = 16) -> Image.Image:
    left = left.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    right = right.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (512 * 2 + gap, 512), "#0f0f12")
    canvas.paste(left, (0, 0))
    canvas.paste(right, (512 + gap, 0))
    return canvas


def _contact_sheet(images: list[Image.Image], cols: int = 3, pad: int = 12) -> Image.Image:
    if not images:
        return _make_checkerboard()
    n = len(images)
    cols = min(cols, n)
    rows = (n + cols - 1) // cols
    thumb = 256
    w = cols * thumb + (cols + 1) * pad
    h = rows * thumb + (rows + 1) * pad
    sheet = Image.new("RGB", (w, h), "#0f0f12")
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        t = im.convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
        sheet.paste(t, (pad + c * (thumb + pad), pad + r * (thumb + pad)))
    return sheet


def _build_image_prompt(object_hint: str, style_key: str) -> str:
    style = STYLE_PRESETS[style_key]
    base = style["prompt_suffix"]
    if object_hint.strip():
        return f"convert the input object ({object_hint.strip()}) into {base}"
    return f"convert the input object into {base}"


def _build_text_prompt(subject: str, style_key: str) -> str:
    style = STYLE_PRESETS[style_key]
    # strip leading "one clean..." from suffix when building freeform text prompts
    return f"one {style_key.lower()} black ink doodle of {subject.strip()}, {style['prompt_suffix'].split(',', 1)[-1].strip()}"


@st.cache_resource(show_spinner=False)
def load_lite_generator():
    """Instant — pure NumPy/Pillow, no downloads."""
    return LiteDoodleGenerator(resolution=512)


@st.cache_resource(show_spinner=False)
def load_pro_generator(model_dir: str, hf_token: str | None):
    """Heavy SD 1.5 + LoRA — optional quality mode."""
    from doodle_inference import DoodleGenerator

    return DoodleGenerator(model_dir, hf_token=hf_token or None, prefer_local=True)


def get_generator():
    return st.session_state.get("generator")


def ensure_lite_ready():
    gen = load_lite_generator()
    st.session_state.generator = gen
    st.session_state.model_ready = True
    st.session_state.engine = "lite"
    st.session_state.model_device = "cpu (lite)"
    st.session_state.model_base = "lite-classical"
    return True, None


def load_pro_model(hf_token: str | None = None):
    status = st.empty()
    bar = st.progress(0.0)

    def progress(msg: str, frac: float):
        status.markdown(f"**Loading Pro model…**  \n`{msg}`")
        bar.progress(min(max(float(frac), 0.0), 1.0))

    try:
        progress("Importing torch / diffusers…", 0.05)
        # Inject progress into DoodleGenerator via ensure + load
        from doodle_inference import DoodleGenerator, ensure_base_model

        ensure_base_model(MODEL_DIR, hf_token=hf_token, progress=progress)
        progress("Building doodle pipeline…", 0.4)
        gen = load_pro_generator(str(MODEL_DIR), hf_token)
        st.session_state.generator = gen
        st.session_state.model_ready = True
        st.session_state.engine = "pro"
        st.session_state.model_device = str(gen.device)
        st.session_state.model_base = str(gen.base_model)
        bar.progress(1.0)
        status.empty()
        bar.empty()
        return True, None
    except Exception as e:
        bar.empty()
        status.empty()
        return False, e


def ensure_gallery():
    if "gallery" not in st.session_state:
        st.session_state.gallery = []  # list of dicts


def push_gallery(mode: str, result: Image.Image, source: Image.Image | None, meta: dict):
    ensure_gallery()
    st.session_state.gallery.insert(
        0,
        {
            "mode": mode,
            "result": result.copy(),
            "source": source.copy() if source is not None else None,
            "meta": meta,
            "ts": time.strftime("%H:%M:%S"),
        },
    )
    # keep last 24
    st.session_state.gallery = st.session_state.gallery[:24]


# ---------------------------------------------------------------------------
# Sidebar — Lite by default (instant). Pro is optional heavy SD mode.
# ---------------------------------------------------------------------------

if "engine" not in st.session_state:
    st.session_state.engine = "lite"

with st.sidebar:
    st.markdown("### ✏️ Inkscape Studio")
    st.caption("Object → clean black-ink doodles")

    st.markdown("---")
    st.markdown("#### Engine")
    if LITE_ONLY:
        # Cloud / Docker Lite image — never offer Pro (no torch stack).
        want_pro = False
        st.session_state.engine = "lite"
        st.caption("Deploy mode · Lite only")
    else:
        engine_choice = st.radio(
            "Mode",
            ["⚡ Lite (deploy-ready)", "🚀 Pro (SD LoRA)"],
            index=0 if st.session_state.engine != "pro" else 1,
            help="Lite: instant, no GPU/downloads. Pro: trained diffusion model (~GB).",
        )
        want_pro = engine_choice.startswith("🚀")

    if not want_pro:
        # Always-on lite path — zero wait.
        ensure_lite_ready()
        ready, load_error = True, None
        st.markdown(
            '<span class="pill pill-ok">● Lite ready · instant</span>',
            unsafe_allow_html=True,
        )
        st.caption("Classical ink filters · CPU · ~0 MB model download")
    else:
        st.caption("Pro uses your LoRA + SD 1.5 (large download on first use).")
        with st.expander("Pro settings", expanded=not st.session_state.get("engine") == "pro"):
            st.text_input(
                "Hugging Face token (optional)",
                type="password",
                placeholder="hf_…",
                key="hf_token_input",
            )
            col_a, col_b = st.columns(2)
            load_clicked = col_a.button("Load Pro", use_container_width=True, type="primary")
            if col_b.button("Unload", use_container_width=True):
                try:
                    load_pro_generator.clear()
                except Exception:
                    pass
                st.session_state.pro_autoload = False
                ensure_lite_ready()
                st.rerun()

        token_value = (st.session_state.get("hf_token_input") or "").strip() or None
        load_error = None
        if (
            st.session_state.get("engine") == "pro"
            and st.session_state.get("generator") is not None
            and not isinstance(st.session_state.get("generator"), LiteDoodleGenerator)
        ):
            ready = True
        elif load_clicked:
            ready, load_error = load_pro_model(token_value)
            if ready:
                st.success("Pro model ready.")
                st.rerun()
            else:
                ensure_lite_ready()
                ready = True
                st.error(f"Pro load failed — staying on Lite. {load_error}")
        else:
            # Fall back to lite so UI still works while Pro not loaded.
            ensure_lite_ready()
            ready = True
            st.markdown(
                '<span class="pill pill-warn">○ Pro not loaded · using Lite</span>',
                unsafe_allow_html=True,
            )

        if st.session_state.get("engine") == "pro" and not isinstance(
            st.session_state.get("generator"), LiteDoodleGenerator
        ):
            st.markdown(
                '<span class="pill pill-ok">● Pro ready</span>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<span class="pill pill-info">Device: {st.session_state.get("model_device", "?")}</span>',
                unsafe_allow_html=True,
            )

    engine = st.session_state.get("engine", "lite")
    is_pro = engine == "pro"

    st.markdown("---")
    st.markdown("#### Style preset")
    style_key = st.selectbox(
        "Ink style",
        list(STYLE_PRESETS.keys()),
        format_func=lambda k: f"{STYLE_PRESETS[k]['emoji']}  {k}",
        help="Presets adjust ink look (Lite) or prompt language (Pro).",
    )
    st.caption(STYLE_PRESETS[style_key]["desc"])

    st.markdown("---")
    st.markdown("#### Generation knobs")
    defaults = STYLE_PRESETS[style_key]
    with st.expander("Advanced controls", expanded=False):
        if is_pro:
            steps = st.slider("Steps", 10, 50, int(defaults["steps"]), 1)
            text_gs = st.slider("Text guidance", 1.0, 15.0, float(defaults["text_gs"]), 0.5)
            image_gs = st.slider(
                "Image guidance",
                1.0,
                3.0,
                float(defaults["image_gs"]),
                0.1,
                help="Higher = stick closer to the photo silhouette.",
            )
            custom_neg = st.text_area(
                "Negative prompt",
                value=STYLE_PRESETS[style_key]["negative"],
                height=100,
            )
        else:
            steps = int(defaults["steps"])
            text_gs = float(defaults["text_gs"])
            image_gs = st.slider(
                "Line strength",
                1.0,
                3.0,
                float(defaults["image_gs"]),
                0.1,
                help="Higher = darker / heavier ink strokes (Lite).",
            )
            custom_neg = STYLE_PRESETS[style_key]["negative"]
            st.caption("Diffusion steps / negative prompt only apply in Pro mode.")

        if "seed_value" not in st.session_state:
            st.session_state.seed_value = 42
        if st.button("🎲 Random seed", use_container_width=True):
            st.session_state.seed_value = random.randint(0, 999_999)
            st.rerun()
        seed = st.number_input(
            "Seed",
            min_value=0,
            max_value=2_147_483_647,
            step=1,
            key="seed_value",
        )

    st.markdown("---")
    st.markdown("#### Gallery")
    ensure_gallery()
    st.caption(f"{len(st.session_state.gallery)} saved results this session")
    if st.button("🗑️ Clear gallery", use_container_width=True):
        st.session_state.gallery = []
        st.rerun()

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------

_engine_label = "Lite · instant deploy" if st.session_state.get("engine", "lite") == "lite" else "Pro · SD LoRA"
st.markdown(
    f"""
<div class="hero">
  <div class="tag">Inkscape Studio · {_engine_label}</div>
  <h1>Turn anything into a doodle</h1>
  <p>
    <b>Lite</b> is on by default — classical ink filters, no GPU, no multi‑GB download.
    Switch to <b>Pro</b> in the sidebar when you want the trained Stable Diffusion doodle model.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main tabs — creative modes
# ---------------------------------------------------------------------------

tab_photo, tab_text, tab_batch, tab_lab, tab_gallery = st.tabs(
    [
        "📷  Photo → Doodle",
        "✍️  Text → Doodle",
        "🎰  Variation Lab",
        "🧪  Compare Lab",
        "🖼️  Gallery",
    ]
)

# ========================= Photo → Doodle =========================
with tab_photo:
    st.markdown("#### Upload an object photo")
    st.caption("Works best with a single object, simple background, and clear silhouette.")

    col_up, col_out = st.columns([1, 1], gap="large")

    with col_up:
        uploaded = st.file_uploader(
            "Image file",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            help="PNG with transparency is composited onto white automatically.",
            key="photo_uploader",
        )
        object_hint = st.text_input(
            "What is it? (optional hint)",
            placeholder="e.g. red apple, ceramic mug, sneakers…",
            key="object_hint",
        )
        prompt_preview = _build_image_prompt(object_hint, style_key)
        with st.expander("Prompt preview", expanded=False):
            st.code(prompt_preview, language=None)

        src_img = None
        if uploaded is not None:
            src_img = Image.open(uploaded)
            st.image(src_img, caption="Source", use_container_width=True)
        else:
            st.image(_make_checkerboard(), caption="Waiting for upload…", use_container_width=True)

        go = st.button(
            "✨ Draw doodle",
            type="primary",
            use_container_width=True,
            disabled=not ready or src_img is None,
            key="btn_photo",
        )

    with col_out:
        result_slot = st.empty()
        if "last_photo_result" in st.session_state:
            result_slot.image(
                st.session_state.last_photo_result,
                caption="Doodle",
                use_container_width=True,
            )
            st.download_button(
                "⬇️ Download PNG",
                data=_pil_to_bytes(st.session_state.last_photo_result),
                file_name=f"doodle_{seed}.png",
                mime="image/png",
                use_container_width=True,
                key="dl_photo",
            )
            if st.session_state.get("last_photo_source") is not None:
                combo = _side_by_side(
                    st.session_state.last_photo_source,
                    st.session_state.last_photo_result,
                )
                st.download_button(
                    "⬇️ Download before/after",
                    data=_pil_to_bytes(combo),
                    file_name=f"doodle_compare_{seed}.png",
                    mime="image/png",
                    use_container_width=True,
                    key="dl_photo_compare",
                )
        else:
            result_slot.image(
                _make_checkerboard(),
                caption="Doodle appears here",
                use_container_width=True,
            )

    if go and src_img is not None:
        gen = get_generator()
        if gen is None:
            st.error("Load the model from the sidebar first.")
        else:
            with st.spinner(f"Inking with «{style_key}» style…"):
                t0 = time.perf_counter()
                out = gen.from_image(
                    src_img,
                    prompt=prompt_preview,
                    negative_prompt=custom_neg,
                    steps=int(steps),
                    text_guidance_scale=float(text_gs),
                    image_guidance_scale=float(image_gs),
                    seed=int(seed),
                    style=style_key,
                )
                elapsed = time.perf_counter() - t0
            st.session_state.last_photo_result = out
            st.session_state.last_photo_source = src_img.convert("RGB")
            push_gallery(
                "photo",
                out,
                src_img.convert("RGB"),
                {
                    "style": style_key,
                    "seed": int(seed),
                    "steps": int(steps),
                    "elapsed": round(elapsed, 2),
                    "prompt": prompt_preview,
                    "engine": st.session_state.get("engine", "lite"),
                },
            )
            st.toast(f"Done in {elapsed:.1f}s", icon="✏️")
            st.rerun()

# ========================= Text → Doodle =========================
with tab_text:
    st.markdown("#### Describe a doodle")
    if st.session_state.get("engine") == "pro":
        st.caption("Pro: neural text → ink doodle.")
    else:
        st.caption("Lite: procedural ink sketch from your words (not neural). Switch to Pro for SD text-to-doodle.")

    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        subject = st.text_input(
            "Subject",
            placeholder="a telescope on a tripod",
            key="text_subject",
        )
        use_raw = st.checkbox("Use raw prompt (ignore style template)", value=False)
        if use_raw:
            text_prompt = st.text_area(
                "Full prompt",
                value="one clean black ink doodle of a microscope, plain white background",
                height=100,
            )
        else:
            text_prompt = _build_text_prompt(subject or "an interesting object", style_key)
            st.code(text_prompt, language=None)

        st.markdown("**Quick ideas**")
        idea_cols = st.columns(2)
        for i, idea in enumerate(TEXT_IDEAS[:6]):
            short = idea.replace("one clean black ink doodle of ", "").split(",")[0]
            if idea_cols[i % 2].button(f"💡 {short}", key=f"idea_{i}", use_container_width=True):
                st.session_state.text_subject = short
                st.session_state._idea_raw = idea
                st.rerun()

        if st.session_state.get("_idea_raw") and use_raw:
            text_prompt = st.session_state.pop("_idea_raw")

        draw_text = st.button(
            "✨ Sketch from words",
            type="primary",
            use_container_width=True,
            disabled=not ready,
            key="btn_text",
        )

    with c2:
        if "last_text_result" in st.session_state:
            st.image(st.session_state.last_text_result, caption="Text doodle", use_container_width=True)
            st.download_button(
                "⬇️ Download PNG",
                data=_pil_to_bytes(st.session_state.last_text_result),
                file_name=f"text_doodle_{seed}.png",
                mime="image/png",
                use_container_width=True,
                key="dl_text",
            )
        else:
            st.image(_make_checkerboard(), caption="Doodle appears here", use_container_width=True)

    if draw_text:
        gen = get_generator()
        if gen is None:
            st.error("Load the model from the sidebar first.")
        else:
            final_prompt = text_prompt if use_raw else _build_text_prompt(
                subject or "an interesting object", style_key
            )
            with st.spinner("Sketching from text…"):
                t0 = time.perf_counter()
                out = gen.from_text(
                    final_prompt,
                    negative_prompt=custom_neg,
                    steps=int(steps),
                    guidance_scale=float(text_gs),
                    seed=int(seed),
                    style=style_key,
                )
                elapsed = time.perf_counter() - t0
            st.session_state.last_text_result = out
            push_gallery(
                "text",
                out,
                None,
                {
                    "style": style_key,
                    "seed": int(seed),
                    "steps": int(steps),
                    "elapsed": round(elapsed, 2),
                    "prompt": final_prompt,
                },
            )
            st.toast(f"Done in {elapsed:.1f}s", icon="✍️")
            st.rerun()

# ========================= Variation Lab =========================
with tab_batch:
    st.markdown("#### Multi-seed variation lab")
    st.caption(
        "Generate a small family of doodles from one photo or prompt — "
        "pick your favourite line."
    )

    var_mode = st.radio(
        "Source",
        ["From photo", "From text"],
        horizontal=True,
        key="var_mode",
    )
    n_vars = st.slider("How many variations?", 2, 6, 3)
    base_seed = st.number_input("Base seed", 0, 2_147_483_647, int(seed), key="var_base_seed")
    seed_spread = st.slider("Seed spacing", 1, 1000, 17, help="Each variation adds this to the base seed.")

    var_src = None
    var_prompt = ""
    if var_mode == "From photo":
        var_up = st.file_uploader(
            "Photo for variations",
            type=["png", "jpg", "jpeg", "webp"],
            key="var_uploader",
        )
        var_hint = st.text_input("Object hint", key="var_hint")
        var_prompt = _build_image_prompt(var_hint, style_key)
        if var_up:
            var_src = Image.open(var_up)
            st.image(var_src, width=220)
    else:
        var_subject = st.text_input("Subject for variations", key="var_subject")
        var_prompt = _build_text_prompt(var_subject or "a curious object", style_key)
        st.code(var_prompt, language=None)

    run_vars = st.button(
        f"🎰 Generate {n_vars} variations",
        type="primary",
        use_container_width=True,
        disabled=not ready or (var_mode == "From photo" and var_src is None),
        key="btn_vars",
    )

    if run_vars:
        gen = get_generator()
        if gen is None:
            st.error("Load the model first.")
        else:
            results = []
            progress = st.progress(0.0, text="Starting…")
            for i in range(n_vars):
                s = int(base_seed) + i * int(seed_spread)
                progress.progress((i) / n_vars, text=f"Variation {i + 1}/{n_vars} · seed {s}")
                if var_mode == "From photo":
                    out = gen.from_image(
                        var_src,
                        prompt=var_prompt,
                        negative_prompt=custom_neg,
                        steps=int(steps),
                        text_guidance_scale=float(text_gs),
                        image_guidance_scale=float(image_gs),
                        seed=s,
                        style=style_key,
                    )
                else:
                    out = gen.from_text(
                        var_prompt,
                        negative_prompt=custom_neg,
                        steps=int(steps),
                        guidance_scale=float(text_gs),
                        seed=s,
                        style=style_key,
                    )
                results.append((s, out))
                push_gallery(
                    "variation",
                    out,
                    var_src.convert("RGB") if var_src else None,
                    {"style": style_key, "seed": s, "steps": int(steps), "prompt": var_prompt},
                )
            progress.progress(1.0, text="Done")
            st.session_state.last_variations = results
            st.rerun()

    if "last_variations" in st.session_state and st.session_state.last_variations:
        results = st.session_state.last_variations
        cols = st.columns(min(3, len(results)))
        for i, (s, im) in enumerate(results):
            with cols[i % len(cols)]:
                st.image(im, caption=f"seed {s}", use_container_width=True)
                st.download_button(
                    "Download",
                    data=_pil_to_bytes(im),
                    file_name=f"var_{s}.png",
                    mime="image/png",
                    key=f"dl_var_{s}_{i}",
                    use_container_width=True,
                )
        sheet = _contact_sheet([im for _, im in results], cols=min(3, len(results)))
        st.image(sheet, caption="Contact sheet", use_container_width=True)
        st.download_button(
            "⬇️ Download contact sheet",
            data=_pil_to_bytes(sheet),
            file_name="doodle_variations.png",
            mime="image/png",
            use_container_width=True,
            key="dl_sheet",
        )

# ========================= Compare Lab =========================
with tab_lab:
    st.markdown("#### Style & guidance compare")
    st.caption(
        "Run the same photo through two different styles or guidance settings side by side."
    )

    lab_up = st.file_uploader(
        "Photo to compare",
        type=["png", "jpg", "jpeg", "webp"],
        key="lab_uploader",
    )
    lab_hint = st.text_input("Object hint", key="lab_hint")

    lc1, lc2 = st.columns(2)
    with lc1:
        st.markdown("**A**")
        style_a = st.selectbox("Style A", list(STYLE_PRESETS.keys()), key="style_a")
        ig_a = st.slider("Image guidance A", 1.0, 3.0, 1.5, 0.1, key="ig_a")
        tg_a = st.slider("Text guidance A", 1.0, 15.0, 7.0, 0.5, key="tg_a")
    with lc2:
        st.markdown("**B**")
        style_b = st.selectbox(
            "Style B",
            list(STYLE_PRESETS.keys()),
            index=min(1, len(STYLE_PRESETS) - 1),
            key="style_b",
        )
        ig_b = st.slider("Image guidance B", 1.0, 3.0, 1.8, 0.1, key="ig_b")
        tg_b = st.slider("Text guidance B", 1.0, 15.0, 7.0, 0.5, key="tg_b")

    lab_seed = st.number_input("Shared seed", 0, 2_147_483_647, 42, key="lab_seed")
    run_lab = st.button(
        "⚖️ Run A vs B",
        type="primary",
        use_container_width=True,
        disabled=not ready or lab_up is None,
        key="btn_lab",
    )

    if run_lab and lab_up is not None:
        gen = get_generator()
        lab_img = Image.open(lab_up)
        pair = []
        for label, sk, ig, tg in [
            ("A", style_a, ig_a, tg_a),
            ("B", style_b, ig_b, tg_b),
        ]:
            p = _build_image_prompt(lab_hint, sk)
            neg = STYLE_PRESETS[sk]["negative"]
            with st.spinner(f"Rendering {label}: {sk}…"):
                out = gen.from_image(
                    lab_img,
                    prompt=p,
                    negative_prompt=neg,
                    steps=int(steps),
                    text_guidance_scale=float(tg),
                    image_guidance_scale=float(ig),
                    seed=int(lab_seed),
                    style=sk,
                )
            pair.append((label, sk, out, p))
            push_gallery(
                "compare",
                out,
                lab_img.convert("RGB"),
                {"style": sk, "seed": int(lab_seed), "label": label, "prompt": p},
            )
        st.session_state.last_compare = {
            "source": lab_img.convert("RGB"),
            "pair": pair,
        }
        st.rerun()

    if "last_compare" in st.session_state:
        data = st.session_state.last_compare
        sc1, sc2, sc3 = st.columns(3)
        sc1.image(data["source"], caption="Source", use_container_width=True)
        for col, (label, sk, out, p) in zip([sc2, sc3], data["pair"]):
            col.image(out, caption=f"{label} · {sk}", use_container_width=True)
            col.download_button(
                f"Download {label}",
                data=_pil_to_bytes(out),
                file_name=f"compare_{label}_{sk.replace(' ', '_')}.png",
                mime="image/png",
                key=f"dl_lab_{label}",
                use_container_width=True,
            )
        trio = Image.new("RGB", (512 * 3 + 24, 512), "#0f0f12")
        src_r = data["source"].resize((512, 512), Image.Resampling.LANCZOS)
        trio.paste(src_r, (0, 0))
        trio.paste(data["pair"][0][2].resize((512, 512)), (512 + 12, 0))
        trio.paste(data["pair"][1][2].resize((512, 512)), (512 * 2 + 24, 0))
        st.image(trio, caption="Source | A | B", use_container_width=True)
        st.download_button(
            "⬇️ Download comparison strip",
            data=_pil_to_bytes(trio),
            file_name="doodle_ab_compare.png",
            mime="image/png",
            use_container_width=True,
            key="dl_lab_strip",
        )

# ========================= Gallery =========================
with tab_gallery:
    st.markdown("#### Session gallery")
    ensure_gallery()
    if not st.session_state.gallery:
        st.info("Nothing here yet — generate some doodles first.")
    else:
        # optional simple post-filters for fun export
        st.markdown("**Export filters** (applied on download only)")
        filt = st.selectbox(
            "Filter",
            ["None", "High contrast", "Soft pencil", "Invert (whiteboard)", "Slight blur edges"],
            key="gallery_filter",
        )

        def apply_filter(im: Image.Image) -> Image.Image:
            im = im.convert("RGB")
            if filt == "High contrast":
                return ImageOps.autocontrast(ImageEnhance.Contrast(im).enhance(1.6))
            if filt == "Soft pencil":
                g = ImageOps.grayscale(im).convert("RGB")
                return ImageEnhance.Sharpness(g).enhance(0.7)
            if filt == "Invert (whiteboard)":
                return ImageOps.invert(im)
            if filt == "Slight blur edges":
                return im.filter(ImageFilter.SMOOTH_MORE)
            return im

        for idx, item in enumerate(st.session_state.gallery):
            with st.container():
                g1, g2, g3 = st.columns([1, 1, 1.2])
                if item["source"] is not None:
                    g1.image(item["source"], caption="Source", use_container_width=True)
                else:
                    g1.markdown(
                        '<div class="card"><h3>Text-only</h3><p>No source image</p></div>',
                        unsafe_allow_html=True,
                    )
                preview = apply_filter(item["result"])
                g2.image(preview, caption=f"{item['mode']} · {item['ts']}", use_container_width=True)
                meta = item["meta"]
                g3.markdown(
                    f"""
                    <div class="card">
                      <h3>{meta.get('style', '—')} · seed {meta.get('seed', '—')}</h3>
                      <p>steps {meta.get('steps', '—')}
                      · {meta.get('elapsed', '—')}s
                      · mode <code>{item['mode']}</code></p>
                      <p style="margin-top:0.5rem;font-size:0.78rem;color:#71717a">{meta.get('prompt', '')[:180]}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                g3.download_button(
                    "Download",
                    data=_pil_to_bytes(preview),
                    file_name=f"gallery_{idx}_{meta.get('seed', 0)}.png",
                    mime="image/png",
                    key=f"dl_gal_{idx}",
                    use_container_width=True,
                )
                st.markdown("---")

        all_imgs = [apply_filter(g["result"]) for g in st.session_state.gallery]
        sheet = _contact_sheet(all_imgs, cols=4)
        st.image(sheet, caption="Full session contact sheet", use_container_width=True)
        st.download_button(
            "⬇️ Download all as contact sheet",
            data=_pil_to_bytes(sheet),
            file_name="doodle_gallery.png",
            mime="image/png",
            use_container_width=True,
            key="dl_full_gallery",
        )

# ---------------------------------------------------------------------------
# Footer tip
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="card" style="margin-top:1.5rem">
  <h3>Tips for better doodles</h3>
  <p>
    • Single object, centred, simple background · • Higher <b>image guidance</b> sticks to the photo shape ·
    • Try <b>Variation Lab</b> when one seed looks off · • Model was trained mostly on apple-like objects —
    other subjects still work via the InstructPix2Pix conditioning, but results vary ·
    • First generation is slower while kernels warm up
  </p>
</div>
""",
    unsafe_allow_html=True,
)
