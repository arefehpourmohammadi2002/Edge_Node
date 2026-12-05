import argparse
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import sleep
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener, urlopen

import mlx.core as mx

if __package__:
    from .expert_runner import Edge_Nodes
else:
    from expert_runner import Edge_Nodes


RELEASE_API = "https://api.github.com/repos/arefehpourmohammadi2002/Edge_Node/releases"


class ReleaseDownloadError(RuntimeError):
    pass


class ReleaseWeights:
    def __init__(self, tag, token=None):
        self.tag = tag
        self.token = token
        self.assets = None

    def _open(self, url, accept, *, authenticated=False):
        request = Request(url, headers={"Accept": accept, "User-Agent": "edge-worker"})
        if authenticated and self.token:
            request.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return urlopen(request, timeout=60)

    @contextmanager
    def checkpoint(self, filename):
        try:
            if self.assets is None:
                url = f"{RELEASE_API}/tags/{quote(self.tag, safe='')}"
                with self._open(url, "application/vnd.github+json", authenticated=True) as response:
                    release = json.load(response)
                self.assets = {
                    asset["name"]: asset for asset in release["assets"]
                    if asset["state"] == "uploaded"
                }
            asset = self.assets.get(filename)
            if asset is None:
                raise ReleaseDownloadError(f"{filename} is missing from release {self.tag}")
        except (OSError, ValueError, KeyError) as exc:
            raise ReleaseDownloadError(f"Cannot read release {self.tag}: {exc}") from exc

        with TemporaryDirectory(prefix="edge-checkpoint-") as directory:
            path = Path(directory) / filename
            digest = hashlib.sha256()
            size = 0
            try:
                url = (
                    f"{RELEASE_API}/assets/{asset['id']}" if self.token
                    else asset["browser_download_url"]
                )
                with self._open(
                    url, "application/octet-stream", authenticated=bool(self.token)
                ) as response, path.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > asset["size"]:
                            raise ReleaseDownloadError(f"Download exceeds expected size: {filename}")
                        output.write(chunk)
                        digest.update(chunk)
                expected_digest = asset.get("digest")
                if size != asset["size"] or (
                    expected_digest and expected_digest != f"sha256:{digest.hexdigest()}"
                ):
                    raise ReleaseDownloadError(f"Download verification failed: {filename}")
            except (OSError, KeyError) as exc:
                raise ReleaseDownloadError(f"Cannot download {filename}: {exc}") from exc
            yield path


# Three projections per route, with one multiply and one add per weight.
FLOPS_PER_ROUTE = 2 * 3 * 2048 * 1408
DEFAULT_MAX_FLOPS = 40_000_000


class Server(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {
                "status": "ok",
                "backend": self.server.backend,
                "adapter": getattr(self.server.edge_node, "adapter_name", None),
                "bandwidth_mbps": self.server.bandwidth_mbps,
            })
        else:
            self.reply(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        use_request = False
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                raise ValueError("Expected a request body")
            body = self.rfile.read(size)
            message = body.decode("utf-8").strip()
            command, _, payload = message.partition(" ")
            node = self.server.edge_node

            if command == "deploy":
                data = json.loads(payload)
                if not isinstance(data, dict):
                    raise ValueError("Expected a dictionary of expert assignments")
                assignments = {int(layer_id): ids for layer_id, ids in data.items()}
                source = getattr(self.server, "checkpoint_source", None)
                node.deploy(assignments, checkpoint_source=source)
                self.reply(200, {"deployed_experts": len(node.experts)})
            elif command == "use":
                use_request = True
                self._transfer_delay(len(body))
                if not node.experts:
                    self.reply(409, {"error": "No experts are deployed"}, simulate_transfer=True)
                    return
                data = json.loads(payload)
                expert_ids = data["expert_ids"]
                hidden_states = data["hidden_states"]
                if (
                    not isinstance(expert_ids, list) or not expert_ids
                    or not isinstance(hidden_states, list)
                    or len(hidden_states) != len(expert_ids)
                ):
                    raise ValueError("Provide one hidden-state row per expert ID")
                estimated_flops = len(expert_ids) * FLOPS_PER_ROUTE
                limit_flops = self.server.max_estimated_flops
                if estimated_flops > limit_flops:
                    self.reply(422, {
                        "error": "Request exceeds this node's workload limit",
                        "estimated_flops": estimated_flops,
                        "limit_flops": limit_flops,
                    }, simulate_transfer=True)
                    return

                if self.server.backend == "vulkan":
                    import numpy as np

                    rows = np.asarray(hidden_states, dtype=np.float16)
                else:
                    rows = mx.array(hidden_states, dtype=mx.float16)
                if rows.ndim != 2:
                    raise ValueError("Provide one hidden-state row per expert ID")
                outputs = node.run_routed_experts(data["layer_id"], rows, expert_ids)
                self.reply(200, {"outputs": outputs.tolist()}, simulate_transfer=True)
            else:
                self.reply(400, {"error": "Expected deploy or use"})
        except ReleaseDownloadError as exc:
            self.reply(502, {"error": str(exc)})
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            self.reply(400, {"error": str(exc)}, simulate_transfer=use_request)

    def _transfer_delay(self, size_bytes):
        bandwidth_mbps = self.server.bandwidth_mbps
        if bandwidth_mbps:
            sleep(size_bytes * 8 / (bandwidth_mbps * 1_000_000))

    def reply(self, status, result, *, simulate_transfer=False):
        body = json.dumps(result, allow_nan=False).encode("utf-8")
        if simulate_transfer:
            self._transfer_delay(len(body))
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def announce_node(registry_url, details, stop):
    http = build_opener(ProxyHandler({}))
    payload = json.dumps(details).encode("utf-8")
    registered = None
    while not stop.is_set():
        request = Request(registry_url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with http.open(request, timeout=3):
                if registered is not True:
                    print(f"Announced {details['node_id']} to {registry_url}", flush=True)
            registered = True
        except OSError as exc:
            if registered is not False:
                print(f"Cannot announce node to {registry_url}: {exc}", flush=True)
            registered = False
        stop.wait(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--release", default=os.environ.get("EDGE_RELEASE", "weights-v1"))
    args = parser.parse_args()
    try:
        max_flops = int(os.environ.get("EDGE_MAX_FLOPS", DEFAULT_MAX_FLOPS))
    except ValueError:
        parser.error("EDGE_MAX_FLOPS must be a positive integer")
    if max_flops <= 0:
        parser.error("EDGE_MAX_FLOPS must be a positive integer")
    try:
        bandwidth_mbps = float(os.environ.get("EDGE_BANDWIDTH_MBPS", "0"))
    except ValueError:
        parser.error("EDGE_BANDWIDTH_MBPS must be a finite nonnegative rate")
    if not math.isfinite(bandwidth_mbps) or bandwidth_mbps < 0:
        parser.error("EDGE_BANDWIDTH_MBPS must be a finite nonnegative rate")

    backend = os.environ.get("EDGE_DEVICE", "mlx")
    if backend == "vulkan":
        if __package__:
            from .vulkan_runner import VulkanEdgeNode
        else:
            from vulkan_runner import VulkanEdgeNode
        node = VulkanEdgeNode()
        print(f"Vulkan adapter: {node.adapter_name}", flush=True)
    elif backend in ("cpu", "mlx"):
        if backend == "cpu":
            mx.set_default_device(mx.cpu)
            mx.disable_compile()
        node = Edge_Nodes({})
    else:
        parser.error("EDGE_DEVICE must be vulkan, cpu, or mlx")

    with HTTPServer((args.bind, args.port), Server) as server:
        server.edge_node = node
        server.backend = backend
        server.checkpoint_source = ReleaseWeights(
            args.release, os.environ.get("EDGE_GITHUB_TOKEN")
        ).checkpoint
        server.max_estimated_flops = max_flops
        server.bandwidth_mbps = bandwidth_mbps
        print(f"Listening on http://{args.bind}:{server.server_port}", flush=True)
        stop = Event()
        if registry_url := os.environ.get("EDGE_REGISTRY_URL"):
            details = {
                "node_id": os.environ["EDGE_NODE_ID"],
                "url": os.environ["EDGE_NODE_URL"],
                "cpus": float(os.environ["EDGE_CPUS"]),
                "memory_mib": int(os.environ["EDGE_MEMORY_MIB"]),
                "backend": backend,
                "adapter": getattr(node, "adapter_name", None),
                "max_estimated_flops": max_flops,
                "bandwidth_mbps": bandwidth_mbps,
            }
            Thread(target=announce_node, args=(registry_url, details, stop), daemon=True).start()
        try:
            server.serve_forever()
        finally:
            stop.set()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
