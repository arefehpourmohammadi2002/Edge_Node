"""Run a seeded experiment with short-lived Docker expert workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4


PORT = 8000


def docker(*args):
    return subprocess.run(
        ["docker", *args], check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()


def event(kind, **fields):
    print(json.dumps({"event": kind, "timestamp": time.time(), **fields}), flush=True)


def wait_until_ready(name, ip, port, timeout):
    deadline = time.monotonic() + timeout
    url = f"http://{ip}:{port}/"
    http = build_opener(ProxyHandler({}))
    while True:
        try:
            with http.open(url + "health", timeout=1) as response:
                health = json.load(response)
                if health.get("status") != "ok":
                    raise ValueError("Unexpected worker health response")
            return url, time.monotonic(), health
        except OSError as exc:
            state = docker("inspect", "--format", "{{.State.Status}} (exit {{.State.ExitCode}})", name)
            if state.startswith(("exited", "dead")):
                raise RuntimeError(f"Worker {state} before becoming ready") from exc
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Worker did not answer /health at {url}: {exc}") from exc
            time.sleep(0.5)


def start_worker(name, config, profile, max_flops, bandwidth_mbps):
    memory = f"{profile['memory_mib']}m"
    ip = config["publish_ip"]
    device = config.get("gpu_device")
    gpu_args = ["--device", f"{device}:{device}:rw"] if device else []
    registry_args = []
    published_port = ""
    if registry_url := config.get("registry_url"):
        # The worker needs to know its externally reachable address at startup.
        with socket.socket() as port_probe:
            port_probe.bind((ip, 0))
            published_port = str(port_probe.getsockname()[1])
        registry_args = [
            "--env", f"EDGE_REGISTRY_URL={registry_url}",
            "--env", f"EDGE_NODE_ID={name}",
            "--env", f"EDGE_NODE_URL=http://{ip}:{published_port}/",
            "--env", f"EDGE_CPUS={profile['cpus']}",
            "--env", f"EDGE_MEMORY_MIB={profile['memory_mib']}",
        ]
    docker(
        "run", "--detach", "--name", name,
        "--cpus", str(profile["cpus"]), "--memory", memory, "--memory-swap", memory,
        "--publish", f"{ip}:{published_port}:{PORT}", "--env", f"EDGE_RELEASE={config['release']}",
        "--env", f"EDGE_MAX_FLOPS={max_flops}",
        "--env", f"EDGE_BANDWIDTH_MBPS={bandwidth_mbps}",
        "--env", f"EDGE_DEVICE={'vulkan' if device else 'cpu'}",
        *gpu_args, *registry_args,
        config["image"],
    )
    port = int(docker("port", name, f"{PORT}/tcp").splitlines()[0].rsplit(":", 1)[1])
    return "127.0.0.1" if ip == "0.0.0.0" else ip, port


def remove_worker(name):
    try:
        docker("rm", "-f", name)
    except subprocess.CalledProcessError as exc:
        if "No such container" not in exc.stderr:
            event("cleanup_failed", node=name, error=exc.stderr.strip())
            return False
    except (OSError, subprocess.TimeoutExpired) as exc:
        event("cleanup_failed", node=name, error=str(exc))
        return False
    return True


def worker_logs(name):
    try:
        return subprocess.run(
            ["docker", "logs", "--tail", "30", name], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def run(config):
    profiles = config["profiles"]
    workload_limits = config["max_estimated_flops_choices"]
    bandwidth_choices = config["bandwidth_mbps_choices"]
    max_nodes = config["max_nodes"]
    if config.get("registry_url") and config["publish_ip"] in ("127.0.0.1", "0.0.0.0"):
        raise ValueError("Set publish_ip to the Ubuntu VM's private IP when using the registry")
    device = config.get("gpu_device")
    if device and not Path(device).is_char_device():
        raise ValueError(f"Vulkan render device not found: {device}. Check ls /dev/dri/renderD*.")
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")
    if not workload_limits or any(type(limit) is not int or limit <= 0 for limit in workload_limits):
        raise ValueError("max_estimated_flops_choices must contain positive integers")
    if not bandwidth_choices or any(
        type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0
        for rate in bandwidth_choices
    ):
        raise ValueError("bandwidth_mbps_choices must contain finite nonnegative rates")
    if not profiles or any(
        profile["weight"] <= 0 or profile["cpus"] <= 0 or profile["memory_mib"] <= 0
        for profile in profiles
    ):
        raise ValueError("Profiles need positive weights, CPU quotas, and memory limits")
    for field in ("arrival_seconds", "lifetime_seconds"):
        low, high = config[field]
        if not 0 < low <= high:
            raise ValueError(f"{field} must contain two positive bounds in increasing order")
    if config["duration_seconds"] <= 0 or config["startup_timeout_seconds"] <= 0:
        raise ValueError("The experiment duration and startup timeout must be positive")

    rng = random.Random(config["seed"])
    bandwidth_rng = random.Random(f"{config['seed']}:bandwidth")
    weights = [profile["weight"] for profile in profiles]
    run_id = uuid4().hex[:8]
    sequence = 0
    active = {}
    pending = {}
    owned = set()
    next_arrival = time.monotonic()
    end = next_arrival + config["duration_seconds"]
    with ThreadPoolExecutor(max_workers=max_nodes) as pool:
        try:
            while (now := time.monotonic()) < end:
                for name, (future, lifetime, max_flops, bandwidth_mbps) in list(pending.items()):
                    if not future.done():
                        continue
                    del pending[name]
                    try:
                        url, ready_at, health = future.result()
                        if device and (health.get("backend") != "vulkan" or not health.get("adapter")):
                            raise RuntimeError("Worker did not report a Vulkan GPU adapter")
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        event("startup_failed", node=name, error=str(exc), logs=worker_logs(name))
                        if remove_worker(name):
                            owned.discard(name)
                    else:
                        active[name] = ready_at + lifetime
                        event("ready", node=name, url=url, max_estimated_flops=max_flops,
                              bandwidth_mbps=bandwidth_mbps, backend=health.get("backend"),
                              adapter=health.get("adapter"))
                for name, expires_at in list(active.items()):
                    if now >= expires_at:
                        event("leaving", node=name, reason="lifetime_expired")
                        if remove_worker(name):
                            owned.discard(name)
                        del active[name]

                if now >= next_arrival:
                    next_arrival = now + rng.uniform(*config["arrival_seconds"])
                    if len(active) + len(pending) < max_nodes:
                        profile = rng.choices(profiles, weights=weights, k=1)[0]
                        lifetime = rng.uniform(*config["lifetime_seconds"])
                        max_flops = rng.choice(workload_limits)
                        bandwidth_mbps = bandwidth_rng.choice(bandwidth_choices)
                        sequence += 1
                        name = f"edge-{run_id}-{sequence}"
                        owned.add(name)
                        try:
                            ip, port = start_worker(name, config, profile, max_flops, bandwidth_mbps)
                        except (OSError, ValueError, subprocess.SubprocessError) as exc:
                            error = getattr(exc, "stderr", None) or str(exc)
                            event("startup_failed", node=name, error=error.strip(), logs=worker_logs(name))
                            if remove_worker(name):
                                owned.discard(name)
                        else:
                            event(
                                "starting", node=name, profile=profile,
                                lifetime_seconds=round(lifetime, 2), max_estimated_flops=max_flops,
                                bandwidth_mbps=bandwidth_mbps,
                            )
                            future = pool.submit(
                                wait_until_ready, name, ip, port, config["startup_timeout_seconds"],
                            )
                            pending[name] = (future, lifetime, max_flops, bandwidth_mbps)
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            for name in active:
                event("leaving", node=name, reason="experiment_ended")
            for name in sorted(owned):
                remove_worker(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path,
                        default=Path(__file__).with_name("experiment.json"))
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_text()))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
