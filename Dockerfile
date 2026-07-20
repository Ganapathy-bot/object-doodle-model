# Lite-only deploy image — no torch / no SD weights.
# Build:  docker build -t inkscape-studio .
# Run:    docker run --rm -p 8501:8501 inkscape-studio

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Public / free-host friendly: hide Pro engine in the UI
    LITE_ONLY=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    TOKENIZERS_PARALLELISM=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# App code only (see .dockerignore — excludes base_sd15, LoRA, etc.)
COPY app.py lite_doodle.py ./
COPY .streamlit ./.streamlit

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

# PORT is set by some hosts (Render, Railway, Cloud Run); default 8501
CMD streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501}
