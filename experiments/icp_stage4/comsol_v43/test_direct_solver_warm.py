"""Probe warm continuation without regenerating the COMSOL study sequence."""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--pp", type=float, required=True)
    parser.add_argument("--pp0", type=float, required=True)
    args = parser.parse_args()
    import mph

    client = mph.start(cores=2)
    try:
        model = client.load(str(args.model.resolve()))
        try:
            if "v43seed" in [str(value) for value in model.java.sol().tags()]:
                model.java.sol().remove("v43seed")
            seed = model.java.sol().create("v43seed")
            seed.study("std2")
            model.java.sol("sol2").copySolution("v43seed")
            variables = model.java.sol("sol2").feature("v1")
            variables.set("initmethod", "sol")
            variables.set("initsol", "v43seed")
            variables.set("solnum", "last")
            variables.set("notsolmethod", "sol")
            variables.set("notsol", "v43seed")
            variables.set("notsolnum", "last")
            model.parameter("pp", f"{args.pp:.12g}")
            model.parameter("pp0", f"{args.pp0:.12g}")
            started = time.perf_counter()
            model.java.sol("sol2").runAll()
            print(f"direct sol2 warm success elapsed={time.perf_counter() - started:.3f}s")
        finally:
            client.remove(model)
    finally:
        try:
            client.clear()
        except Exception:
            pass
        try:
            import mph.session

            if getattr(client, "port", None):
                client.disconnect()
            server = getattr(mph.session, "server", None)
            if server is not None and server.running():
                server.stop()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
