"""Reference examples for time alignment, device response and command limits."""

import json
import unittest

import numpy as np

from pl_field.signals import encode_signals, realize_signals


class TestSignals(unittest.TestCase):
    def test_two_drives_irregular_clock(self):
        signals = {
            "main": {"time": [0, 0.25, 1], "value": [0, 8, 0], "unit": "W"},
            "bias": {"time": [0, 0.6, 1], "value": [2, 0, 0], "unit": "V"},
        }
        options = {"integral": True, "windows": [0.5, 1], "products": [["main", "bias"]]}
        z = encode_signals(signals, [0.5, 1], options)
        np.testing.assert_allclose(z["main*bias"], [16, 0])
        np.testing.assert_allclose(z["main.integral"], [2, 6])
        self.assertEqual(z["main.mean_0.5s"][1], 8)
        self.assertEqual(z["main.mean_1s"][1], 6)
        self.assertAlmostEqual(z["bias.mean_1s"][1], 1.2)
        with self.assertRaisesRegex(ValueError, "overlap"):
            realize_signals(signals, {"exclusive": [["main", "bias"]]})

    def test_late_observation_and_causal_filter(self):
        record = {
            "kind": "observed",
            "unit": "A",
            "time": [0.0, 0.1, 0.2, 0.3, 0.4],
            "arrival": [0.01, 0.2, 0.3, 0.4, 0.6],
            "value": [1, None, 2, 80, 5],
            "valid": [True, False, True, True, True],
        }
        cfg = {"channels": {"sensor": {"age": True, "median": 3}}}

        def prefix():
            return encode_signals({"sensor": record}, [0.1, 0.25, 0.5], cfg)

        z = prefix()
        np.testing.assert_allclose(z["sensor.value"], [1, 1, 2])
        np.testing.assert_allclose(z["sensor.age"], [0.1, 0.25, 0.2])
        record["value"][-1] = -500
        np.testing.assert_equal(prefix()["sensor.value"], z["sensor.value"])
        cfg["channels"]["sensor"]["max_age"] = 0.2
        with self.assertRaisesRegex(ValueError, "max_age"):
            prefix()

    def test_exact_response_between_knots(self):
        # u(t)=10, tau=.1 and y(0)=0.  The source reaches the load at 0.3 s.
        signal = {"rf": {"time": [0.11, 0.9], "value": [10, 10], "unit": "W"}}
        opts = {
            "channels": {"rf": {"tick": 0.1, "delay": 0.2, "tau": 0.1, "initial": 0}},
            "integral": True,
            "windows": [0.2],
        }
        r = json.loads(json.dumps(realize_signals(signal, opts)))
        self.assertEqual(r["rf"]["time"], [0.3, 1.1])
        z = encode_signals(signal, [0, 0.4], opts)
        np.testing.assert_allclose(z["rf.value"], [0, 10 * (1 - np.exp(-1))])
        self.assertAlmostEqual(z["rf.integral"][1], np.exp(-1))
        self.assertAlmostEqual(z["rf.mean_0.2s"][1], np.exp(-1) / 0.2)

    def test_ramp_and_rounded_limits(self):
        signal = {"p": {"time": [0, 0.76], "value": [0, 4], "unit": "W"}}
        cfg = {"interpolation": "linear", "tick": 0.5, "max_slew": 4, "max_energy": 2}
        opts = {"channels": {"p": cfg}, "integral": True}
        z = encode_signals(signal, [0.25, 1], opts)
        np.testing.assert_allclose(z["p.value"], [1, 4])
        np.testing.assert_allclose(z["p.integral"], [0.125, 2])
        # Energy before rounding is 1.52 J, after rounding it is 2 J.
        cfg["max_energy"] = 1.8
        with self.assertRaisesRegex(ValueError, "max_energy"):
            realize_signals(signal, opts)
        signal["p"]["time"][1] = 0.2
        with self.assertRaisesRegex(ValueError, "collision"):
            realize_signals(signal, opts)
