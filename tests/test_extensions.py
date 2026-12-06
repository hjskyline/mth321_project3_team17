"""Regression tests for derivative control, trajectory planning and square-grid heat."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.fft import dst, dstn
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from experiments import flux_study as fs
from experiments import heat as h
from experiments import heat2d as sq
from experiments import startup_control as sc
from experiments import trajectory_spacetime as ts
from experiments.transfer import initial_data, operator


class OneDimensionalTests(unittest.TestCase):
    def test_derivative_locations_endpoints_and_parseval(self):
        u = np.array([0.3, 0.8, -0.2])
        np.testing.assert_array_equal(h.flux_grid(4), [1/8, 3/8, 5/8, 7/8])
        np.testing.assert_allclose(h.flux(u), [-1.2, -2, 4, -0.8])
        np.testing.assert_allclose(h.curvature(u), operator(4) @ u)
        for m in (2, 4, 17):
            u = np.cos(3.1 * h.grid(m)) - 0.25
            energy = dst(u, type=1, norm="ortho")**2 / m
            rates = h.rate(m, np.arange(1, m))
            for degree, norm in ((1, h.h1_semi), (2, h.h2_semi)):
                np.testing.assert_allclose(norm(u)**2, energy @ rates**degree, rtol=2e-14)

    def test_variant_switches_and_factor_reuse(self):
        for name, count, intervals in (("Rannacher4q", 4, 1), ("Rannacher2x2", 2, 2)):
            u = np.array([0.8, 0.3, -0.5])
            dt = 0.014
            lap = operator(4).toarray()
            eye = np.eye(3)
            be = np.linalg.solve(eye - (dt/count)*lap, eye)
            cn = np.linalg.solve(eye - dt*lap/2, eye + dt*lap/2)
            with patch.object(h, "splu", wraps=h.splu) as lu:
                states = h.evolve(u, dt, 4, name, range(5))
                self.assertEqual(lu.call_count, 2 if count == 4 else 1)
            expected = u.copy()
            for j in range(1, 5):
                expected = (np.linalg.matrix_power(be, count) if j <= intervals else cn) @ expected
                np.testing.assert_allclose(states[j], expected, atol=2e-15, rtol=0)
            np.testing.assert_array_equal(u, states[0])
            self.assertAlmostEqual(h.gain(name, 1.9), (1 + 1.9/count)**-count)
            self.assertEqual(sc.StartupPlan(name, 3, 0).solves, count*3)

    def test_norm_selection_against_dense_exponential(self):
        u = np.array([0.1, 0.7, 1.0, -0.2, 0.3, 0.0, 0.2])
        dt = 0.017
        ref = expm(dt * operator(8).toarray()) @ u
        for norm, measure in (("h1", h.h1_semi), ("h2", h.h2_semi), ("l2", h.l2)):
            for tol in (0.2, 0.005, 1e-5):
                plan = sc.choose_norm(u, dt, tol, norm)
                actual = measure(sc.first_interval(u, dt, plan) - ref)
                self.assertAlmostEqual(actual, plan.predicted_error, delta=2e-11)
                self.assertLessEqual(actual, tol)
        self.assertEqual(sc.choose(u, dt, 0.02), sc.choose_norm(u, dt, 0.02, include_rt4q=False))
        for norm, tol in (("energy", 1.0), ("h2", -1.0), ("l2", 1e-25)):
            with self.assertRaises(ValueError):
                sc.choose_norm(u, dt, tol, norm)

    def test_trajectory_budget_and_tie_order(self):
        m, n, dt = 16, 4, 0.01
        u = h.mode(m, 2) - 0.3*h.mode(m, 11)
        ref = ts.exact_grid_eigh(m, u, dt*np.arange(1, n + 1))
        np.testing.assert_allclose(ref[-1], expm(n*dt*operator(m).toarray()) @ u, atol=1e-14)
        tol = 0.01
        plan = sc.choose_trajectory(u, dt, n, tol, include_rt4q=True)
        peak = np.max(np.linalg.norm(sc.simulate_trajectory(u, dt, n, plan) - ref, axis=1))/np.sqrt(m)
        self.assertAlmostEqual(peak, plan.predicted_peak, places=14)
        self.assertLessEqual(peak, tol)
        # Check cheaper candidates and earlier ties with actual integrations.
        chosen = (plan.total_solves, plan.later_parts, plan.first_parts, plan.first_method)
        starts = [("CN", p, p) for p in (1, 2, 4, 8, 16, 32, 64)]
        for name, parts, cost in starts + [("Rannacher", 1, 2), ("Rannacher4q", 1, 4)]:
            for later in (1, 2, 4, 8, 16, 32):
                work = cost + (n - 1)*later
                if (work, later, parts, name) < chosen:
                    other = sc.TrajectoryPlan(name, parts, later, work, 0)
                    diff = sc.simulate_trajectory(u, dt, n, other) - ref
                    self.assertGreater(max(h.l2(d) for d in diff), tol)
        single = sc.choose_trajectory(u, dt, 1, 2.0)
        self.assertEqual(single.total_solves, 1)
        self.assertEqual(sc.simulate_trajectory(u, dt, 1, single).shape, (1, m - 1))
        with self.assertRaises(ValueError):
            sc.choose_trajectory(u, dt, n, 1e-25)


class SquareGridTests(unittest.TestCase):
    def test_geometry_operator_and_spectral_reference(self):
        for m in (2, 7, 16):
            x, y = sq.grid_2d(m)
            np.testing.assert_array_equal(x[:, 0], h.grid(m))
            np.testing.assert_array_equal(y[0], h.grid(m))
            u = np.cos(1.7*x)*np.sin(2.8*y) + x*y**2
            dt = 0.012
            ref = expm_multiply(dt*sq.operator_2d(m), u.ravel()).reshape(u.shape)
            np.testing.assert_allclose(sq.exact_grid_2d_spectral(u, dt), ref, atol=1e-12, rtol=0)
            self.assertAlmostEqual(sq.l2_2d(u)**2, np.sum(u*u)/m**2)
        cross = sq.initial_data_2d(16, "2D Hot Cross")
        self.assertEqual(cross[5, 5], 0.75)
        self.assertEqual(cross[3, 3], 0)
        self.assertEqual(cross[7, 3], 0.5)
        self.assertEqual(sq.initial_data_2d(16, "2D Grid Spike")[7, 7], 1)

    def test_all_solvers_on_nonsymmetric_field(self):
        m, dt = 4, 0.03
        u = np.arange(9).reshape(3, 3)/9
        a = dt*operator(m).toarray()
        b = dt*sq.operator_2d(m).toarray()
        for method in ("ADI", "ADI-Rannacher", "ADI-Rannacher4q", "CN2D", "Rannacher2D", "Rannacher4q2D"):
            adi = method.startswith("ADI")
            solver = sq.evolve_2d_adi if adi else sq.evolve_2d_cn_sparse
            lap = a if adi else b
            eye = np.eye(lap.shape[0])
            cn = np.linalg.solve(eye - lap/2, eye + lap/2)
            parts = 4 if "4q" in method else 2
            be = np.linalg.matrix_power(np.linalg.inv(eye - lap/parts), parts)
            expected = u.copy()
            factor = "cholesky_banded" if adi else "splu"
            with patch.object(sq, factor, wraps=getattr(sq, factor)) as spy:
                states = solver(u, dt, 3, method, [0, 1, 2])
                self.assertEqual(spy.call_count, 2 if parts == 4 else 1)
            for step in range(1, 4):
                update = be if step == 1 and "Rannacher" in method else cn
                if adi:
                    expected = update @ expected @ update.T
                else:
                    expected = (update @ expected.ravel()).reshape(u.shape)
                np.testing.assert_allclose(states[step], expected, atol=2e-15, rtol=0)
            np.testing.assert_array_equal(states[0], u)

    def test_controller_predictions_and_invalid_inputs(self):
        u = sq.initial_data_2d(16, "2D Hot Cross")
        dt = 1/64
        exact = sq.exact_grid_2d_spectral(u, dt)
        for tol in (1, 0.01, 0.001, 1e-5):
            plan = sq.choose_2d(u, dt, tol)
            err = sq.l2_2d(sq.first_interval_2d(u, dt, plan) - exact)
            self.assertAlmostEqual(err, plan.predicted_error, places=13)
            self.assertLessEqual(err, tol)
        for data, tol in ((u, 1e-30), (u, np.nan), (u[0], 1)):
            with self.assertRaises(ValueError):
                sq.choose_2d(data, dt, tol)
        with self.assertRaises(ValueError):
            sq.evolve_2d_adi(u, dt, 2, "ADI", [3])


class StudyTests(unittest.TestCase):
    def schema(self, rows, count, columns):
        self.assertEqual(len(rows), count)
        expected = set(columns.split())
        self.assertTrue(all(set(row) == expected for row in rows))

    def timings(self, rows):
        for row in rows:
            samples = [row[f"run_{i}_ms"] for i in range(1, 6)]
            self.assertGreater(min(samples), 0)
            self.assertEqual((min(samples), np.median(samples), max(samples)),
                             (row["min_ms"], row["median_ms"], row["max_ms"]))

    def test_trajectory_and_plateau(self):
        cases, steps, timings = ts.trajectory_study()
        self.schema(cases, 96, "profile M steps dt tolerance policy startup first_parts later_parts "
                    "solves first_error peak_error end_error peak_step passed")
        self.schema(steps, 896, "profile M steps tolerance policy step t error")
        self.schema(timings, 2, "policy cases passed_cases total_solves median_ms min_ms max_ms "
                    "run_1_ms run_2_ms run_3_ms run_4_ms run_5_ms")
        self.timings(timings)
        self.assertEqual([(r["passed_cases"], r["total_solves"]) for r in timings], [(38, 594), (48, 688)])
        rows = ts.space_time_study()
        self.schema(rows, 36, "M steps T dt space_error time_error total_error solves")
        for r in rows:
            if r["steps"] == 256:
                self.assertLess(r["time_error"], 0.01*r["space_error"])

    def test_tutorial_b_and_c(self):
        rows = ts.tutorial_benchmarks()
        self.schema(rows, 8, "benchmark method M steps T r metric observed reference rel_diff")
        np.testing.assert_allclose([r["observed"] for r in rows[:4]],
                                   [-0.95924446, 0.0002431417434, -1.03921362, 2192.6319849],
                                   atol=1e-8, rtol=0)
        self.assertLess(max(r["rel_diff"] for r in rows[4:]), 1e-3)

    def test_flux_diagnostics_and_transfer(self):
        profiles, errors = fs.flux_diagnostics()
        self.schema(profiles, 4*(127*2 + 128), "quantity profile step t coord exact cn rannacher "
                    "rannacher4q rannacher2x2")
        self.schema(errors, 32, "profile method step t dt intervals u_l2_pde u_linf_pde u_l2_time "
                    "flux_l2_pde flux_linf_pde flux_l2_time curv_l2_pde curv_linf_pde curv_l2_time")
        for qty in ("u", "flux", "curv"):
            part = [r for r in profiles if (r["profile"], r["quantity"], r["step"]) == ("Tent", qty, 1)]
            np.testing.assert_array_equal([r["coord"] for r in part],
                                          h.flux_grid(128) if qty == "flux" else h.grid(128))
            err = np.linalg.norm([r["cn"] - r["exact"] for r in part]) / np.sqrt(128)
            self.assertAlmostEqual(err, errors[0][qty + "_l2_pde"])
        rows = fs.flux_controller_transfer()
        self.schema(rows, 81, "profile intervals dt rel_tol l2_tol h1_tol l2_plan_method l2_plan_substeps "
                    "l2_plan_solves l2_plan_l2_err l2_plan_h1_err l2_plan_passes_h1 h1_plan_method "
                    "h1_plan_substeps h1_plan_solves h1_plan_predicted h1_plan_actual h1_plan_l2_err")
        self.assertEqual(sum(not r["l2_plan_passes_h1"] for r in rows), 44)
        self.assertTrue(all(r["h1_plan_actual"] <= r["h1_tol"] for r in rows))

    def test_regime_atlas_matches_scalar_selection(self):
        with patch.object(sc, "dst", wraps=sc.dst) as transform:
            rows = fs.regime_atlas()
            self.assertEqual(transform.call_count, 1)
        self.schema(rows, 3200, "norm dt r rel_tol category method substeps solves predicted_rel_err")
        self.assertEqual(len({(r["norm"], r["dt"], r["rel_tol"]) for r in rows}), 3200)
        u = initial_data(128, "Square pulse")
        for r in rows[::47]:
            norm0 = h.l2(u) if r["norm"] == "l2" else h.h1_semi(u)
            plan = sc.choose_norm(u, r["dt"], r["rel_tol"]*norm0, r["norm"])
            self.assertEqual((plan.method, plan.solves, plan.substeps),
                             (r["method"], r["solves"], r["substeps"]))
            self.assertAlmostEqual(plan.predicted_error/norm0, r["predicted_rel_err"])

    def test_convergence_and_modal_signs(self):
        rows = sq.convergence_2d()
        self.schema(rows, 22, "study method intervals mode_x mode_y steps T h dt r l2_error "
                    "linf_error pairwise_order")
        finest = [r for r in rows if (r["study"] == "space" and r["intervals"] == 64)
                  or (r["study"] == "time" and r["steps"] == 256)]
        self.assertEqual(len(finest), 6)
        self.assertTrue(all(abs(r["pairwise_order"] - 2) < 0.05 for r in finest))
        rows = sq.corner_mode_2d()
        self.schema(rows, 64, "mode_type kx ky z_axis dt method signed_amplitude predicted exact_grid")
        for r in rows:
            if r["method"] == "ADI" and r["z_axis"] > 2:
                self.assertEqual(r["signed_amplitude"] > 0, r["kx"] == r["ky"])

    def test_plate_fields_power_and_metrics(self):
        rows, snapshots = sq.plate_2d_study()
        self.schema(rows, 16, "method step t dt intervals linf_pde l2_pde l2_time min_temp "
                    "max_temp high_freq_energy_frac")
        keys = {"x", "initial"}
        for step in (1, 2, 4, 8):
            for label in ("adi", "cn2d", "exact", "adi_rannacher", "adi_rannacher4q"):
                key = f"{label}_step{step}"
                keys.update((key, "spec_" + key))
                u, spec = snapshots[key], snapshots["spec_" + key]
                self.assertEqual(u.shape, (63, 63))
                self.assertEqual(u.dtype, np.float64)
                power = dstn(u, type=1, norm="ortho")**2
                np.testing.assert_allclose(spec, power/power.sum(), atol=2e-15)
        self.assertEqual(set(snapshots), keys)
        for r in rows:
            key = r["method"].lower().replace("-", "_") + f'_step{r["step"]}'
            frac = 1 - snapshots["spec_" + key][:32, :32].sum()
            self.assertAlmostEqual(frac, r["high_freq_energy_frac"], places=14)

    def test_2d_transfer_and_matched_cost(self):
        rows, costs = sq.transfer_and_cost_2d()
        self.schema(rows, 54, "profile intervals dt tolerance selected first_parts sweeps predicted_l2 "
                    "actual_l2 adi_l2 adi_rannacher_l2 min_temp")
        self.assertTrue(all(abs(r["actual_l2"] - r["predicted_l2"]) <= 2e-11
                            and r["actual_l2"] <= r["tolerance"] for r in rows))
        self.schema(costs, 16, "intervals unknowns target policy first_method first_parts total_steps "
                    "first_l2_err final_l2_err median_ms min_ms max_ms run_1_ms run_2_ms run_3_ms "
                    "run_4_ms run_5_ms")
        self.timings(costs)
        self.assertTrue(all(r["first_l2_err"] <= 0.01 and r["total_steps"] >= 8 for r in costs))
        largest = [r for r in costs if r["intervals"] == 128 and r["policy"] == "ADI Controlled"][0]
        self.assertEqual(largest["first_method"], "ADI-Rannacher4q")
