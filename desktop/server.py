"""Private loopback server. The desktop host owns the stdin pipe."""
import os
import sys
from http.server import ThreadingHTTPServer
from threading import Thread

from app import Handler


def main():
    # Child processes also run from the sealed, read-only application bundle.
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"
    for key in ("PYTHONHOME", "PYTHONPATH"):
        os.environ.pop(key, None)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            print(server.server_port, flush=True)
            sys.stdin.buffer.read(1)  # EOF on window close or launcher crash
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
