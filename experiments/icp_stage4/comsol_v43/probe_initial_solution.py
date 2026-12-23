"""Read-only probe of COMSOL initial-solution property values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _probe_feature(feature: Any, properties: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in properties:
        item: dict[str, Any] = {}
        try:
            item["value"] = str(feature.getString(name))
        except Exception as exc:
            item["value_error"] = f"{type(exc).__name__}: {exc}"
        try:
            allowed = feature.getAllowedPropertyValues(name)
            item["allowed"] = [str(value) for value in allowed] if allowed is not None else None
        except Exception as exc:
            item["allowed_error"] = f"{type(exc).__name__}: {exc}"
        result[name] = item
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    import mph

    client = mph.start(cores=2)
    try:
        model = client.load(str(args.model.resolve()))
        try:
            payload = {
                "study_fstat_property_names": [
                    str(value) for value in model.java.study("std2").feature("fstat").properties()
                ],
                "solver_v1_property_names": [
                    str(value) for value in model.java.sol("sol2").feature("v1").properties()
                ],
                "study_fstat": _probe_feature(
                    model.java.study("std2").feature("fstat"),
                    [
                        "useinitsol",
                        "initmethod",
                        "initsol",
                        "initsoluse",
                        "initsolusesolnum",
                        "solnum",
                        "solnumhide",
                        "usesol",
                        "notsolmethod",
                        "notsol",
                        "notsoluse",
                        "notsolusesolnum",
                        "notsolnum",
                        "keepnotsolstatic",
                    ],
                ),
                "solver_v1": _probe_feature(
                    model.java.sol("sol2").feature("v1"),
                    [
                        "initmethod",
                        "initsol",
                        "solnum",
                        "notsolmethod",
                        "notsol",
                        "notsoluse",
                        "notsolusesolnum",
                        "notsolnum",
                        "keepnotsolstatic",
                    ],
                ),
                "solution_tags": [str(value) for value in model.java.sol().tags()],
                "solution_collection_methods": sorted(
                    {
                        str(method.getName())
                        for method in model.java.sol().getClass().getMethods()
                        if any(token in str(method.getName()).lower() for token in ("copy", "create", "clone", "solution"))
                    }
                ),
                "solution_methods": sorted(
                    {
                        str(method.getName())
                        for method in model.java.sol("sol2").getClass().getMethods()
                        if any(token in str(method.getName()).lower() for token in ("copy", "create", "clone", "solution"))
                    }
                ),
                "solution_collection_signatures": sorted(
                    str(method)
                    for method in model.java.sol().getClass().getMethods()
                    if str(method.getName()) in {"copy", "create"}
                ),
                "solution_signatures": sorted(
                    str(method)
                    for method in model.java.sol("sol2").getClass().getMethods()
                    if str(method.getName()) in {"copySolution", "createSolution"}
                ),
                "solution_attach_signatures": sorted(
                    str(method)
                    for method in model.java.sol("sol2").getClass().getMethods()
                    if str(method.getName()) in {"attach", "study"}
                ),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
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
