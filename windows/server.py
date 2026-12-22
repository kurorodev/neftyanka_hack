"""Private loopback server. The desktop host owns the stdin pipe."""
import sys
from http.server import ThreadingHTTPServer
from threading import Thread

from app import Handler


def main():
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
