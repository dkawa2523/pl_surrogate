import json

import numpy as np

from plasma_surrogate.core.artifact_store import ArtifactStore, dumps_json


def _strict_json(text):
    def reject(number):
        raise ValueError(f"Nonstandard JSON number: {number}")
    return json.loads(text, parse_constant=reject)


def test_result_json_preserves_finite_values_and_unavailable_reasons(tmp_path):
    payload = {"metric": float("nan"), "reason": "zero_mean", "n_valid": np.int64(0),
               "nested": [{"value": np.float32(np.inf)}, (float("-inf"), np.float64(2.5))],
               "valid": np.bool_(False)}
    output = ArtifactStore(tmp_path).save_json("result.json", payload)
    parsed = _strict_json(output.read_text(encoding="utf-8"))
    assert parsed == {"metric": None, "reason": "zero_mean", "n_valid": 0,
                      "nested": [{"value": None}, [None, 2.5]], "valid": False}
    assert _strict_json(dumps_json(payload)) == parsed
    assert np.isnan(payload["metric"])
    assert np.isposinf(payload["nested"][0]["value"])


def test_finite_json_keeps_existing_representation():
    payload = {"units": "K", "targets": ["temperature"], "score": 0.25, "reason": None}
    assert dumps_json(payload, sort_keys=True) == json.dumps(payload, sort_keys=True)
