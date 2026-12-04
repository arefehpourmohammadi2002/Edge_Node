import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import mlx.core as mx

if __package__:
    from .expert_runner import Edge_Nodes
else:
    from expert_runner import Edge_Nodes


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
                node.deploy(assignments)
                self.reply(200, {"deployed_experts": len(node.experts)})
            elif command == "use":
                if not node.experts:
                    self.reply(409, {"error": "No experts are deployed"})
                    return
                data = json.loads(payload)
                rows = mx.array(data["hidden_states"], dtype=mx.float16)
                expert_ids = data["expert_ids"]
                if rows.ndim != 2 or not expert_ids or rows.shape[0] != len(expert_ids):
                    raise ValueError("Provide one hidden-state row per expert ID")
                outputs = node.run_routed_experts(data["layer_id"], rows, expert_ids)
                self.reply(200, {"outputs": outputs.tolist()})
            else:
                self.reply(400, {"error": "Expected deploy or use"})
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
    args = parser.parse_args()

    with HTTPServer((args.bind, args.port), Server) as server:
        server.edge_node = Edge_Nodes({})
        print(f"Listening on http://{args.bind}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
