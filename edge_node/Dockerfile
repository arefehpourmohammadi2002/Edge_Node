FROM ubuntu:26.04

WORKDIR /app
ENV PATH="/opt/venv/bin:$PATH" EDGE_DEVICE=vulkan WGPU_BACKEND_TYPE=Vulkan \
    PYTHONUNBUFFERED=1 XDG_RUNTIME_DIR=/tmp/edge-runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-venv ca-certificates libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && python -m pip install --no-cache-dir 'mlx[cpu]==0.32.5' 'wgpu==0.33.0' numpy safetensors \
    && mkdir -m 700 /tmp/edge-runtime
COPY server.py expert_runner.py vulkan_runner.py ./edge_node/

EXPOSE 8000
CMD ["python", "-m", "edge_node.server", "--bind", "0.0.0.0"]
