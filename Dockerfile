# ===== Dockerfile: a recipe for a "box" (image) that holds Python, the libraries and the app =====
# Build:  docker build -t virtual-tryon .
# Run:    docker run --gpus all -p 7860:7860 -e WEIGHTS_REPO=your-hf-name/virtual-tryon-weights \
#                    -v hf-cache:/home/app/.cache/huggingface virtual-tryon
# Open:   http://localhost:7860
# Each line below is one "layer". Docker caches layers, so lines that rarely change go first.

# 1. Start from a small official image that already has Python 3.12 (the same Python the Space uses).
FROM python:3.12-slim

# 2. Where PyTorch comes from. Default = PyPI, whose Linux torch includes CUDA (works on NVIDIA GPUs and on CPU).
#    CI passes the CPU-only index instead: a much smaller download, enough for tests.
ARG TORCH_INDEX_URL=https://pypi.org/simple

# 3. Settings every container from this image gets.
#    GRADIO_SERVER_NAME=0.0.0.0 -> listen to the outside world, not only inside the box.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/home/app/.cache/huggingface

# 4. A normal (non-root) user: if the app is ever tricked, it can't change the whole box.
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/hf_space

# 5. Libraries FIRST (slow, rarely change) and code LATER (fast, changes often) -> rebuilds reuse this layer.
COPY hf_space/requirements.txt .
RUN pip install --index-url "$TORCH_INDEX_URL" "$(grep '^torch==' requirements.txt)" \
 && pip install -r requirements.txt gradio==6.33.0

# 6. The app code, owned by the app user (it writes the example pictures next to app.py at start-up).
COPY --chown=app:app hf_space/ .
RUN chown app:app /home/app/hf_space
USER app

# 7. Documentation for humans and tools: the app listens on port 7860.
EXPOSE 7860

# 8. Docker asks "are you alive?" every 30 s. The first start downloads ~5-12 GB of models, so allow 30 min.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30m --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860', timeout=5)"

# 9. What runs when the container starts.
CMD ["python", "app.py"]
