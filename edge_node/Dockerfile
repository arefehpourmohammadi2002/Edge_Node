FROM python:3.12-slim

WORKDIR /app
ENV EDGE_DEVICE=cpu PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir 'mlx[cpu]==0.32.5' numpy safetensors
COPY server.py expert_runner.py ./edge_node/

EXPOSE 8000
CMD ["python", "-m", "edge_node.server", "--bind", "0.0.0.0"]
