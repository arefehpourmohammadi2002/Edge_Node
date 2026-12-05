import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import mlx.core as mx

if __package__:
    from .expert_runner import Edge_Nodes
    from .release_weights import ReleaseDownloadError, ReleaseWeights
else:
    from expert_runner import Edge_Nodes
    from release_weights import ReleaseDownloadError, ReleaseWeights


# Three projections per route, with one multiply and one add per weight.
FLOPS_PER_ROUTE = 2 * 3 * 2048 * 1408
DEFAULT_MAX_FLOPS = 40_000_000


class Server(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                raise ValueError("Expected a request body")
            message = self.rfile.read(size).decode("utf-8").strip()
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
                if not node.experts:
                    self.reply(409, {"error": "No experts are deployed"})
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
                    })
                    return

                rows = mx.array(hidden_states, dtype=mx.float16)
                if rows.ndim != 2:
                    raise ValueError("Provide one hidden-state row per expert ID")
                outputs = node.run_routed_experts(data["layer_id"], rows, expert_ids)
                self.reply(200, {"outputs": outputs.tolist()})
            else:
                self.reply(400, {"error": "Expected deploy or use"})
        except ReleaseDownloadError as exc:
            self.reply(502, {"error": str(exc)})
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            self.reply(400, {"error": str(exc)})

    def reply(self, status, result):
        body = json.dumps(result, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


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

    with HTTPServer((args.bind, args.port), Server) as server:
        server.edge_node = Edge_Nodes({})
        server.checkpoint_source = ReleaseWeights(
            args.release, os.environ.get("EDGE_GITHUB_TOKEN")
        ).checkpoint
        server.max_estimated_flops = max_flops
        print(f"Listening on http://{args.bind}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
