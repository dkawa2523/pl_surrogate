"""Reference examples for time alignment, device response and command limits."""

import json
import unittest

import numpy as np

from pl_field import encode_signals, realize_signals


class TestSignals(unittest.TestCase):
    def test_two_drives_irregular_clock(self):
        signals = {
            "main": {"time": [0, 0.25, 1], "value": [0, 8, 0], "unit": "W"},
            "bias": {"time": [0, 0.6, 1], "value": [2, 0, 0], "unit": "V"},
        }
        pair = [["main", "bias"]]
        options = {"integral": True, "windows": [0.5, 1], "products": pair, "product_integrals": pair}
        z = encode_signals(signals, [0.5, 1], options)
        np.testing.assert_allclose(z["main*bias"], [16, 0])
        np.testing.assert_allclose(z["main*bias.integral"], [4, 5.6])
        np.testing.assert_allclose(z["main.integral"], [2, 6])
        self.assertEqual(z["main.mean_0.5s"][1], 8)
        self.assertEqual(z["main.mean_1s"][1], 6)
        self.assertAlmostEqual(z["bias.mean_1s"][1], 1.2)
        with self.assertRaisesRegex(ValueError, "overlap"):
            realize_signals(signals, {"exclusive": [["main", "bias"]]})
        signals["bias"]["value"] = np.array([2j, 0, 0])
        with self.assertRaisesRegex(ValueError, "real"):
            encode_signals(signals, [0.5], options)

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

    def test_decimal_limits_are_inclusive(self):
        ramp = dict(unit="W", time=[0, 0.1, 0.2, 0.3, 0.4], value=[0, 1, 2, 3, 4])
        sensor = dict(ramp, kind="observed", time=[3600 + t for t in ramp["time"]])
        step = dict(unit="W", time=[0, 0.1, 0.2], value=[1, 2, 0])
        # A short window at a large clock offset, with and without a long prior integral.
        for start in (36000, 0):
            pulse = dict(unit="W", time=[start, 36000.00000001], value=[1, 0])
            z = encode_signals({"p": pulse}, [pulse["time"][-1]], {"windows": [1e-8]})
            self.assertAlmostEqual(z["p.mean_0.00000001s"][0], 1)
        for record, config, limit in [
            (sensor, {"max_age": 0.1}, "max_age"),
            (ramp, {"interpolation": "linear", "max_slew": 10}, "max_slew"),
            (dict(unit="W", time=[0, 1], value=[1, 2]),
             {"interpolation": "linear", "tau": 1e-6, "max_slew": 1}, "max_slew"),
            (step, {"max_energy": 0.3}, "max_energy"),
        ]:
            with self.subTest(limit=limit):
                end = record["time"][-1]
                options = {"channels": {"p": config}}
                encode_signals({"p": record}, [end], options)
                config[limit] *= 1 - 1e-8
                with self.assertRaisesRegex(ValueError, limit):
                    encode_signals({"p": record}, [end], options)

    def test_equal_response_and_relaxation_times(self):
        signals = dict(cmd=dict(time=[0, 1, 2], value=[1, 0, 0], unit="W"))
        options = dict(channels=dict(cmd=dict(tau=1, initial=0)), relaxations=[1])

        def response(t):
            return 1 - (1 + t) * np.exp(-t)

        result = encode_signals(signals, [0, 2], options)
        self.assertAlmostEqual(result["cmd.memory_1s"][1], response(2) - response(1))
