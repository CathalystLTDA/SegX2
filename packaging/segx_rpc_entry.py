"""PyInstaller entry point for the frozen JSON-RPC sidecar (segx-rpc)."""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from segx.rpc import serve

    serve()
