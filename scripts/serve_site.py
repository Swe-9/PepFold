"""Serve site/ locally with the same headers the Hugging Face static Space sends (cross-origin isolation, so ONNX
Runtime can use multi-threaded WebAssembly).  .venv/bin/python scripts/serve_site.py [port]"""
import http.server
import os
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        super().end_headers()


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site"))
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8020
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
