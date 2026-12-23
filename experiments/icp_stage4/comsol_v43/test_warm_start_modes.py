"""One-off COMSOL probe for safe copied-solution warm starts."""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    import mph

    client = mph.start(cores=2)
    try:
        model = client.load(str(args.model.resolve()))
        try:
            if args.cold:
                started = time.perf_counter()
                model.java.study("std2").feature("fstat").set("useinitsol", "off")
                model.java.study("std2").feature("fstat").set("usesol", "off")
                model.java.study("std2").run()
                print(f"cold repeat success elapsed={time.perf_counter() - started:.3f}s")
                return 0
            tags = [str(value) for value in model.java.sol().tags()]
            if "v43seed" in tags:
                model.java.sol().remove("v43seed")
            seed = model.java.sol().create("v43seed")
            seed.study("std2")
            model.java.sol("sol2").copySolution("v43seed")
            step = model.java.study("std2").feature("fstat")
            print("allowed after copy", [str(value) for value in step.getAllowedPropertyValues("initsol")])
            step.set("useinitsol", "on")
            step.set("initmethod", "sol")
            step.set("initsol", "v43seed")
            step.set("solnum", "last")
            step.set("usesol", "on")
            step.set("notsolmethod", "sol")
            step.set("notsol", "v43seed")
            step.set("notsolnum", "last")
            started = time.perf_counter()
            model.java.study("std2").run()
            print(f"copied-solution warm solve success elapsed={time.perf_counter() - started:.3f}s")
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
