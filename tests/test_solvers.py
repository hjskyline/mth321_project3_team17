import unittest

import numpy as np
from scipy.linalg import expm

from heat_project.heat import METHODS, amplification, discrete_exact, modal_rate, sine_mode, solve
from heat_project.wave import leapfrog, wave_leapfrog_solve


class HeatTests(unittest.TestCase):
    def test_boundary_rows_against_dense_step(self):
        initial = np.array([0.25, 1.0, 0.5])
        original = initial.copy()
        lap = 16 * np.array([[-2, 1, 0], [1, -2, 1], [0, 1, -2]], dtype=float)
        dt = 0.01
        identity = np.eye(3)
        half = identity - dt * lap / 2
        expected = {
            "ftcs": (identity + dt * lap) @ initial,
            "be": np.linalg.solve(identity - dt * lap, initial),
            "cn": np.linalg.solve(half, (identity + dt * lap / 2) @ initial),
            "rannacher": np.linalg.solve(half, np.linalg.solve(half, initial)),
        }
        for method, reference in expected.items():
            with self.subTest(method=method):
                states = solve(initial, dt, dt, method, history=True)
                np.testing.assert_allclose(states.final, reference, atol=1e-13, rtol=0)
                np.testing.assert_array_equal(states.states[0], original)
        np.testing.assert_array_equal(initial, original)

    def test_shortened_last_step_for_each_method(self):
        intervals, dt, remaining = 8, 0.007, 0.002
        final_time = 2 * dt + remaining
        initial = sine_mode(intervals)
        rate = modal_rate(intervals, 1)
        for method in METHODS:
            with self.subTest(method=method):
                result = solve(initial, dt, final_time, method, history=True)
                first = amplification(method, dt * rate)
                regular = "cn" if method == "rannacher" else method
                expected = first * amplification(regular, dt * rate)
                expected *= amplification(regular, remaining * rate)
                np.testing.assert_allclose(result.times, [0, dt, 2 * dt, final_time])
                self.assertEqual(result.times[-1], final_time)
                np.testing.assert_allclose(result.final, expected * initial, atol=1e-13, rtol=0)

    def test_short_first_interval_and_zero_duration(self):
        initial = sine_mode(8)
        self.assertEqual(solve(initial, 0.01, 0.0, "cn").times[0], 0.0)
        out = solve(initial, 0.01, 0.003, "rannacher", history=True)
        factor = amplification("rannacher", 0.003 * modal_rate(8, 1))
        np.testing.assert_array_equal(out.times, [0, 0.003])
        np.testing.assert_allclose(out.final, factor * initial, atol=1e-13, rtol=0)

    def test_semidiscrete_oracle_against_dense_matrix_exponential(self):
        initial = np.array([1.0, 0.1, 0.7])
        lap = 16 * np.array([[-2, 1, 0], [1, -2, 1], [0, 1, -2]], dtype=float)
        reference = expm(0.017 * lap) @ initial
        np.testing.assert_allclose(discrete_exact(initial, 0.017), reference, atol=1e-13, rtol=0)

    def test_ftcs_rejects_supercritical_step_by_default(self):
        initial = sine_mode(16)
        dt = 0.51 / 16**2
        with self.assertRaisesRegex(ValueError, "FTCS requires"):
            solve(initial, dt, dt, "ftcs")


class WaveTests(unittest.TestCase):
    def test_taylor_start_includes_initial_velocity(self):
        displacement = np.zeros(15)
        velocity = sine_mode(16)
        dt = 0.01
        solution = leapfrog(displacement, velocity, dt, 2, "taylor")
        np.testing.assert_allclose(solution[1], dt * velocity, atol=1e-14, rtol=0)

    def test_wave_course_endpoint_with_shortened_last_step(self):
        n, dt, final_time = 63, 0.006, 0.05
        full_steps, remainder = 8, 0.002
        rate = modal_rate(n + 1, 1)
        angle = np.arccos(1 - 0.5 * dt**2 * rate)
        last = np.cos(full_steps * angle)
        previous = np.cos((full_steps - 1) * angle)
        amplitude = (last + (remainder / dt) * (last - previous)
                     - 0.5 * remainder * (dt + remainder) * rate * last)
        x, result, t = wave_leapfrog_solve(n, dt, final_time)
        self.assertEqual(t, final_time)
        np.testing.assert_allclose(result, amplitude * sine_mode(n + 1), atol=1e-13, rtol=0)
        self.assertLess(np.max(np.abs(result - np.sin(np.pi * x) * np.cos(np.pi * t))), 1e-5)


if __name__ == "__main__":
    unittest.main()
