#!/bin/bash
set -euo pipefail

repo=arefehpourmohammadi2002/Edge_Node
repo_url="https://github.com/$repo.git"
tag=${EDGE_RELEASE:-weights-v1}
target=${EDGE_DIR:-"$HOME/Edge_Node"}
bind_ip=${1:-127.0.0.1}
port=${EDGE_PORT:-8000}
python=${EDGE_PYTHON:-"$HOME/mlx-test/bin/python"}
if [[ ! -x $python ]]; then
    python=$(command -v python3)
fi

export GIT_TERMINAL_PROMPT=0
git_args=(-c credential.helper=)
if [[ -n ${EDGE_GITHUB_TOKEN:-} ]]; then
    git_args+=(-c 'credential.helper=!f() { if [ "$1" = get ]; then printf "username=x-access-token\npassword=%s\n" "$EDGE_GITHUB_TOKEN"; fi; }; f')
fi
if [[ -d "$target/.git" ]]; then
    if [[ $(git -C "$target" remote get-url origin) != "$repo_url" ]]; then
        echo "Unexpected Git remote in $target" >&2
        exit 1
    fi
    EDGE_GITHUB_TOKEN="${EDGE_GITHUB_TOKEN:-}" \
        git "${git_args[@]}" -C "$target" pull --ff-only
else
    EDGE_GITHUB_TOKEN="${EDGE_GITHUB_TOKEN:-}" \
        git "${git_args[@]}" clone "$repo_url" "$target"
fi
cd "$target"

if [[ ! -x .venv/bin/python ]]; then
    "$python" -m venv .venv
fi
.venv/bin/python -m pip install mlx numpy safetensors

.venv/bin/python - "$bind_ip" "$port" "${EDGE_STARTUP_TIMEOUT:-120}" "$tag" <<'PY'
import json
import math
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

bind_ip, port, startup_timeout = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tag = sys.argv[4]
if startup_timeout <= 0:
    sys.exit("EDGE_STARTUP_TIMEOUT must be a positive number of seconds")
host = "127.0.0.1" if bind_ip == "0.0.0.0" else bind_ip
url = f"http://{host}:{port}/"
local_http = build_opener(ProxyHandler({}))

def post(command, payload):
    body = (command + " " + json.dumps(payload)).encode()
    with local_http.open(Request(url, data=body), timeout=300) as response:
        return json.load(response)

# Avoid accidentally sending a deployment to an already-running server.
with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind((bind_ip, port))
    except OSError as exc:
        sys.exit(f"Cannot bind {bind_ip}:{port}: {exc}. Stop any existing edge server first.")

print(f"Starting edge server at {url} (waiting up to {startup_timeout} seconds)", flush=True)
with subprocess.Popen(
    [sys.executable, "-u", "-m", "edge_node.server", "--bind", bind_ip, "--port", str(port), "--release", tag]
) as server:
    try:
        deadline = time.monotonic() + startup_timeout
        while True:
            if server.poll() is not None:
                sys.exit(f"Edge server exited ({server.returncode})")
            try:
                with socket.create_connection((host, port), timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    sys.exit(
                        f"Edge server process {server.pid} did not listen at {url} "
                        f"within {startup_timeout} seconds. "
                        "Check MLX startup with .venv/bin/python -u -c "
                        "'import mlx.core as mx; print(mx.default_device())'."
                    )
                time.sleep(0.25)

        if post("deploy", {"3": [4, 5]})["deployed_experts"] != 2:
            sys.exit("Deployment test failed")
        outputs = post("use", {
            "layer_id": 3,
            "expert_ids": [4, 5],
            "hidden_states": [[0.25] * 2048, [0.5] * 2048],
        })["outputs"]
        if len(outputs) != 2 or any(
            len(row) != 2048 or not all(map(math.isfinite, row)) for row in outputs
        ):
            sys.exit("Inference test returned invalid output")
        print(f"Deployment and inference tests passed. Server running at {url}", flush=True)
        sys.exit(server.wait())
    except KeyboardInterrupt:
        pass
    finally:
        if server.poll() is None:
            server.terminate()
PY
