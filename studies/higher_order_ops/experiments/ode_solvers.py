import numpy as np
import scipy.integrate as itg
from scipy.integrate._ivp import rk, radau, bdf
from scipy.sparse import issparse, eye_array
from scipy.sparse.linalg import splu


class RK21(rk.RungeKutta):
    order = 1
    error_estimator_order = 1
    n_stages = 1
    C = np.array([0.0])
    A = np.array([[0.0]])
    B = np.array([1.0])
    E = np.array([-0.5, 0.5])
    P = np.array([[1.0, 1, -1], [0, -1, 1]])


class FixedStepODESolverMixin:
    def init_fixed_step(self, t0, t_bound, num_steps):
        self.num_steps = num_steps
        self.steps_taken = 0
        self.step_ts = np.linspace(t0, t_bound, num_steps + 1)
        max_step = np.max(np.abs(self.step_ts[1:] - self.step_ts[:-1]))
        first_step = np.abs(self.step_ts[1] - self.step_ts[0])
        return max_step, first_step

    def _calc_y_f_new(self, t_new, h, h_abs):
        raise NotImplementedError

    def _step_impl(self):
        t = self.t
        y = self.y

        t_new = self.step_ts[self.steps_taken + 1]
        h = t_new - t
        h_abs = np.abs(h)

        min_step = 10 * np.abs(np.nextafter(t, self.direction * np.inf) - t)
        if h_abs < min_step:
            return False, self.TOO_SMALL_STEP

        y_new, f_new = self._calc_y_f_new(t_new, h, h_abs)
        if y_new is False:
            return y_new, f_new

        self.h_previous = h
        self.t_old = t
        self.t = t_new
        self.y_old = y
        self.y = y_new

        self.h_abs = h_abs
        self.f = f_new
        self.steps_taken += 1

        return True, None


class FixedStepRK(FixedStepODESolverMixin, rk.RungeKutta):
    def __init__(
        self, fun, t0, y0, t_bound, num_steps=50, vectorized=False, **extraneous
    ):
        itg._ivp.common.warn_extraneous(extraneous)

        max_step, first_step = self.init_fixed_step(t0, t_bound, num_steps)

        super().__init__(
            fun,
            t0,
            y0,
            t_bound,
            max_step=max_step,
            rtol=1e-3,
            atol=1e-6,
            vectorized=vectorized,
            first_step=first_step,
        )

    def _calc_y_f_new(self, t_new, h, h_abs):
        return rk.rk_step(
            self.fun, self.t, self.y, self.f, h, self.A, self.B, self.C, self.K
        )


class FixedStepRK1(FixedStepRK, RK21):
    pass


class FixedStepRK3(FixedStepRK, itg.RK23):
    pass


class FixedStepRK5(FixedStepRK, itg.RK45):
    pass


class FixedStepRK8(FixedStepRK, itg.DOP853):
    pass


class FixedStepRadau(FixedStepODESolverMixin, itg.Radau):
    def __init__(
        self,
        fun,
        t0,
        y0,
        t_bound,
        num_steps=50,
        jac=None,
        jac_sparsity=None,
        vectorized=False,
        first_step=None,
        **extraneous,
    ):
        itg._ivp.common.warn_extraneous(extraneous)
        max_step, first_step = self.init_fixed_step(t0, t_bound, num_steps)
        super().__init__(
            fun,
            t0,
            y0,
            t_bound,
            max_step=max_step,
            rtol=1e-3,
            atol=1e-6,
            jac=jac,
            jac_sparsity=jac_sparsity,
            vectorized=vectorized,
            first_step=first_step,
        )

    def _calc_y_f_new(self, t_new, h, h_abs):
        t = self.t
        y = self.y
        f = self.f

        J = self.J
        LU_real = self.LU_real
        LU_complex = self.LU_complex

        current_jac = self.current_jac
        jac = self.jac

        message = None

        if self.sol is None:
            Z0 = np.zeros((3, y.shape[0]))
        else:
            Z0 = self.sol(t + h * radau.C).T - y

        scale = self.atol + np.abs(y) * self.rtol

        converged = False
        while not converged:
            if LU_real is None or LU_complex is None:
                LU_real = self.lu(radau.MU_REAL / h * self.I - J)
                LU_complex = self.lu(radau.MU_COMPLEX / h * self.I - J)

            converged, n_iter, Z, rate = radau.solve_collocation_system(
                self.fun,
                t,
                y,
                h,
                Z0,
                scale,
                self.newton_tol,
                LU_real,
                LU_complex,
                self.solve_lu,
            )

            if not converged:
                if current_jac:
                    break

                J = self.jac(t, y, f)
                current_jac = True
                LU_real = None
                LU_complex = None

        if not converged:
            return False, "collocation failed to converge"

        y_new = y + Z[-1]
        ZE = Z.T.dot(radau.E) / h

        recompute_jac = jac is not None and n_iter > 2 and rate > 1e-3

        if recompute_jac:
            LU_real = None
            LU_complex = None

        f_new = self.fun(t_new, y_new)
        if recompute_jac:
            J = jac(t_new, y_new, f_new)
            current_jac = True
        elif jac is not None:
            current_jac = False

        self.Z = Z

        self.LU_real = LU_real
        self.LU_complex = LU_complex
        self.current_jac = current_jac
        self.J = J

        return y_new, f_new

    def _step_impl(self):
        success, message = super()._step_impl()
        if success:
            self.sol = self._compute_dense_output()
        return success, message


class FixedStepBDF(FixedStepODESolverMixin, itg.BDF):
    def __init__(
        self,
        fun,
        t0,
        y0,
        t_bound,
        num_steps=50,
        jac=None,
        jac_sparsity=None,
        vectorized=False,
        first_step=None,
        **extraneous,
    ):
        itg._ivp.common.warn_extraneous(extraneous)
        max_step, first_step = self.init_fixed_step(t0, t_bound, num_steps)
        super().__init__(
            fun,
            t0,
            y0,
            t_bound,
            max_step=max_step,
            rtol=1e-3,
            atol=1e-6,
            jac=jac,
            jac_sparsity=jac_sparsity,
            vectorized=vectorized,
            first_step=first_step,
        )

    def _calc_y_f_new(self, t_new, h, h_abs):
        t = self.t
        D = self.D

        atol = self.atol
        rtol = self.rtol
        order = self.order

        alpha = self.alpha
        gamma = self.gamma
        error_const = self.error_const

        J = self.J
        LU = self.LU
        current_jac = self.jac is None

        y_predict = np.sum(D[: order + 1], axis=0)

        scale = atol + rtol * np.abs(y_predict)
        psi = np.dot(D[1 : order + 1].T, gamma[1 : order + 1]) / alpha[order]

        converged = False
        c = h / alpha[order]
        while not converged:
            if LU is None:
                LU = self.lu(self.I - c * J)

            converged, n_iter, y_new, d = bdf.solve_bdf_system(
                self.fun,
                t_new,
                y_predict,
                c,
                psi,
                LU,
                self.solve_lu,
                scale,
                self.newton_tol,
            )

            if not converged:
                if current_jac:
                    break
                J = self.jac(t_new, y_predict)
                LU = None
                current_jac = True

        if not converged:
            return False, "BDF system failed to converge"

        scale = atol + rtol * np.abs(y_new)
        error = error_const[order] * d
        error_norm = bdf.norm(error / scale)

        self.n_equal_steps += 1

        # Update differences. The principal relation here is
        # D^{j + 1} y_n = D^{j} y_n - D^{j} y_{n - 1}. Keep in mind that D
        # contained difference for previous interpolating polynomial and
        # d = D^{k + 1} y_n.
        D[order + 2] = d - D[order + 1]
        D[order + 1] = d
        for i in reversed(range(order + 1)):
            D[i] += D[i + 1]

        if self.n_equal_steps < order + 1:
            return y_new, D[1] / h

        if order > 1:
            error_m = error_const[order - 1] * D[order]
            error_m_norm = bdf.norm(error_m / scale)
        else:
            error_m_norm = np.inf

        if order < bdf.MAX_ORDER:
            error_p = error_const[order + 1] * D[order + 2]
            error_p_norm = bdf.norm(error_p / scale)
        else:
            error_p_norm = np.inf

        error_norms = np.array([error_m_norm, error_norm, error_p_norm])
        with np.errstate(divide="ignore"):
            factors = error_norms ** (-1 / np.arange(order, order + 3))

        delta_order = np.argmax(factors) - 1
        order += delta_order
        self.order = order

        bdf.change_D(D, order, 1.0)
        self.n_equal_steps = 0
        self.LU = None

        return y_new, D[1] / h


class FixedStepTheta(FixedStepRK1):
    def __init__(
        self,
        fun,
        t0,
        y0,
        t_bound,
        jac=None,
        jac_sparsity=None,
        theta=0.0,
        num_steps=50,
        vectorized=False,
        **extraneous,
    ):
        itg._ivp.common.warn_extraneous(extraneous)
        self.theta = theta
        super().__init__(
            fun,
            t0,
            y0,
            t_bound,
            num_steps=num_steps,
            vectorized=vectorized,
        )

        self.jac_factor = None
        self.jac, self.J = itg.Radau._validate_jac(self, jac, jac_sparsity)
        if issparse(self.J):

            def lu(A):
                self.nlu += 1
                return splu(A)

            def solve_lu(LU, b):
                return LU.solve(b)

            # TODO: use I = eye_array(self.n, format="csc") after spmatrix removed
            I = self.J.__class__(eye_array(self.n)).tocsc()
        else:

            def lu(A):
                self.nlu += 1
                return lu_factor(A, overwrite_a=True)

            def solve_lu(LU, b):
                return lu_solve(LU, b, overwrite_b=True)

            I = np.identity(self.n)

        self.lu = lu
        self.solve_lu = solve_lu
        self.I = I
        self.LU = None

    def _calc_y_f_new(self, t_new, h, h_abs):
        # was lookin at this https://geochum.github.io/posts/theta-method-backward-euler-crank-nicolson/
        theta = self.theta
        y = self.y
        f = self.f
        J = self.J

        def _ensure_LU():
            LU = self.LU
            if LU is None:
                LU = self.lu(self.I - theta * h * J)
                self.LU = LU
            return LU

        if theta == 0.0:
            y_new = y + h * f
        elif theta == "Rannacher":
            theta = 0.5
            self.theta = theta
            LU = _ensure_LU()
            y_new = self.solve_lu(LU, self.solve_lu(LU, y))
        else:
            LU = _ensure_LU()
            y_new = self.solve_lu(LU, y + (1.0 - theta) * h * f)

        f_new = self.fun(t_new, y_new)
        self.K[0, :] = f
        self.K[1, :] = f_new
        return y_new, f_new
