"""HTTP adapter for GemBench evaluation.

The client posts a msgpack observation to /predict and receives an 8D
keyframe action. A fixed pool handles connections and a single worker
runs inference so all clients share one model instance.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer

import msgpack_numpy

msgpack_numpy.patch()


class PooledHTTPServer(HTTPServer):
    request_queue_size = 512
    daemon_threads = True

    def __init__(self, address, handler, workers: int = 16) -> None:
        super().__init__(address, handler)
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="http")

    def process_request(self, request, client_address) -> None:
        self.pool.submit(self._serve, request, client_address)

    def _serve(self, request, client_address) -> None:
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=13003)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("opts", nargs="*")
    args = parser.parse_args()

    from sim.gembench_actioner import StateVLAActioner

    model_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
    actioner = model_thread.submit(StateVLAActioner, args.checkpoint, args.device, args.opts).result()
    served = [0]
    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError:
        libc = None

    def host_memory_gb() -> float:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30

    def infer(body: bytes) -> bytes:
        batch = msgpack_numpy.unpackb(body, raw=False)
        action = actioner.predict(**batch)
        served[0] += 1
        if served[0] % 100 == 0 and libc is not None:
            libc.malloc_trim(0)  # hand the freed observation buffers back to the system
        if served[0] % args.log_every == 0:
            print(f"[server] {served[0]} requests served, host memory {host_memory_gb():.1f} GB", flush=True)
        return msgpack_numpy.packb(action)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # one request per connection: no thread is held by an idle connection

        def do_POST(self) -> None:  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                payload = model_thread.submit(infer, body).result()
            except Exception as error:  # report the failure to the log, answer "no action"
                print(f"[server] request failed: {error!r}", flush=True)
                payload = msgpack_numpy.packb(None)
            del body
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802  (readiness probe)
            payload = b"ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args) -> None:  # silence per-request logging
            pass

    server = PooledHTTPServer((args.ip, args.port), Handler)
    print(f"[server] ready on http://{args.ip}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
