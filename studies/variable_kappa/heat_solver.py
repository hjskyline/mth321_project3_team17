import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu


# ========================================
# Time step calculation
# ========================================

def get_time_steps(T, dt):

    # Check the time parameters
    if T <= 0 or dt <= 0:
        raise ValueError("T and dt must be positive.")

    # Calculate the number of time steps
    ratio = T / dt

    # Avoid extra steps caused by floating-point rounding
    if np.isclose(
        ratio,
        round(ratio),
        rtol=1e-12,
        atol=1e-12
    ):
        n_steps = max(1, int(round(ratio)))
    else:
        n_steps = int(np.ceil(ratio))

    # Adjust dt to reach the final time exactly
    actual_dt = T / n_steps

    return n_steps, actual_dt


# ========================================
# Diffusion coefficient
# ========================================

def diffusivity(x, alpha):

    return 1.0 + alpha * x


# ========================================
# Spatial discretisation
# ========================================

# Build the spatial operator for the
# variable-coefficient heat equation
def build_operator(N, alpha):

    # Check the input parameters
    if N < 1:
        raise ValueError("N must be at least 1.")

    if alpha < 0:
        raise ValueError("Alpha must be non-negative.")

    # Step 1: Create the spatial grid
    # N is the number of interior points
    h = 1.0 / (N + 1)
    x = np.linspace(0, 1, N + 2)

    # Step 2: Find the midpoints between neighbouring nodes
    x_mid = (x[:-1] + x[1:]) / 2

    # Step 3: Calculate the diffusion coefficient
    # at each midpoint
    k_mid = diffusivity(x_mid, alpha)

    # Step 4: Calculate the main diagonal
    # Each value contains the coefficients on both sides
    main_diag = -(k_mid[:-1] + k_mid[1:]) / h**2

    # Step 5: Calculate the upper and lower diagonals
    # Both diagonals are the same because L is symmetric
    off_diag = k_mid[1:-1] / h**2

    # Step 6: Construct the sparse tridiagonal matrix
    # The boundary values are zero and are not included
    L = diags(
        [off_diag, main_diag, off_diag],
        offsets=[-1, 0, 1],
        shape=(N, N),
        format="csc"
    )

    return x, h, L


# ========================================
# FTCS method
# ========================================

def solve_ftcs(
    N, alpha, T, dt, u0,
    source=None,
    allow_unstable=False
):

    # Check the time parameters
    if T <= 0 or dt <= 0:
        raise ValueError("T and dt must be positive.")

    # Step 1: Build the spatial operator
    x, h, L = build_operator(N, alpha)

    # Step 2: Set the initial condition
    # Only use the interior nodes
    x_interior = x[1:-1]

    U = np.asarray(
        u0(x_interior),
        dtype=float
    ).copy()

    # Step 3: Calculate the number of time steps
    # Use the shared function to avoid rounding problems
    n_steps, dt = get_time_steps(T, dt)

    # Step 4: Check the sufficient stability condition
    k_max = 1.0 + alpha

    dt_limit = h**2 / (2 * k_max)

    # Allow unstable time steps only for stability tests
    if not allow_unstable and dt > dt_limit:
        raise ValueError(
            "The time step is too large for FTCS."
        )

    # Step 5: Update the solution at each time step
    for n in range(n_steps):

        t = n * dt

        # Calculate the spatial term
        rhs = L @ U

        # Add the source term if it is given
        if source is not None:
            rhs = rhs + source(x_interior, t)

        # Forward Euler time step
        U = U + dt * rhs

    # Step 6: Add the zero boundary values
    U_full = np.zeros(N + 2)

    U_full[1:-1] = U

    return x, U_full


# ========================================
# Crank-Nicolson method
# ========================================

def solve_cn(N, alpha, T, dt, u0, source=None):

    # Check the time parameters
    if T <= 0 or dt <= 0:
        raise ValueError("T and dt must be positive.")

    # Step 1: Build the spatial operator
    x, h, L = build_operator(N, alpha)

    # Step 2: Set the initial condition
    x_interior = x[1:-1]

    U = np.asarray(
        u0(x_interior),
        dtype=float
    ).copy()

    # Step 3: Calculate the number of time steps
    # Use the same function as FTCS
    n_steps, dt = get_time_steps(T, dt)

    # Step 4: Construct the CN matrices
    I = eye(N, format="csc")

    A = I - dt / 2 * L
    B = I + dt / 2 * L

    # Step 5: Factorise A only once
    # The matrix stays the same during the simulation
    lu = splu(A.tocsc())

    # Step 6: Update the solution at each time step
    for n in range(n_steps):

        t = n * dt

        # Calculate the right-hand side
        rhs = B @ U

        # Use the average source term at two time levels
        if source is not None:

            rhs = rhs + dt / 2 * (
                source(x_interior, t)
                + source(x_interior, t + dt)
            )

        # Solve the linear system for the next time level
        U = lu.solve(rhs)

    # Step 7: Add the zero boundary values
    U_full = np.zeros(N + 2)

    U_full[1:-1] = U

    return x, U_full


# ========================================
# Basic numerical tests
# ========================================

if __name__ == "__main__":

    # ----------------------------------------
    # Test 1: Variable-coefficient operator
    # ----------------------------------------

    N = 3
    alpha = 1

    x, h, L = build_operator(N, alpha)

    print("Spatial grid:")
    print(x)

    print("\nSpatial step size:")
    print(h)

    print("\nSpatial operator:")
    print(L.toarray())

    # Compare with the matrix calculated by hand
    expected_variable = np.array([
        [-40, 22, 0],
        [22, -48, 26],
        [0, 26, -56]
    ])

    assert np.allclose(
        L.toarray(),
        expected_variable,
        atol=1e-12,
        rtol=0
    )

    print("Variable-coefficient test passed.")


    # ----------------------------------------
    # Test 2: Constant-coefficient operator
    # ----------------------------------------

    x, h, L_constant = build_operator(
        N=3,
        alpha=0
    )

    print("\nConstant-coefficient operator:")
    print(L_constant.toarray())

    expected_constant = np.array([
        [-32, 16, 0],
        [16, -32, 16],
        [0, 16, -32]
    ])

    # Check that alpha = 0 gives the original operator
    assert np.allclose(
        L_constant.toarray(),
        expected_constant,
        atol=1e-12,
        rtol=0
    )

    print("Constant-coefficient test passed.")


    # ----------------------------------------
    # Test 3: FTCS one-step test
    # ----------------------------------------

    def initial_condition(x):
        return np.sin(np.pi * x)

    N = 3
    alpha = 1
    T = 0.01
    dt = 0.01

    x, U_ftcs = solve_ftcs(
        N,
        alpha,
        T,
        dt,
        initial_condition
    )

    print("\nFTCS solution after one step:")
    print(np.round(U_ftcs, 6))

    # Reference values calculated by hand
    expected_ftcs = np.array([
        0.0,
        0.644264,
        0.859411,
        0.571127,
        0.0
    ])

    assert np.allclose(
        U_ftcs,
        expected_ftcs,
        atol=1e-6,
        rtol=0
    )

    print("FTCS one-step test passed.")


    # ----------------------------------------
    # Test 4: Crank-Nicolson one-step test
    # ----------------------------------------

    x, U_cn = solve_cn(
        N,
        alpha,
        T,
        dt,
        initial_condition
    )

    print("\nCN solution after one step:")
    print(np.round(U_cn, 6))

    # Matrices calculated by hand
    A_test = np.array([
        [1.20, -0.11, 0.0],
        [-0.11, 1.24, -0.13],
        [0.0, -0.13, 1.28]
    ])

    B_test = np.array([
        [0.80, 0.11, 0.0],
        [0.11, 0.76, 0.13],
        [0.0, 0.13, 0.72]
    ])

    # Initial values at the interior nodes
    U0 = np.array([
        np.sqrt(2) / 2,
        1.0,
        np.sqrt(2) / 2
    ])

    # Calculate a reference using a dense solver
    expected_cn = np.linalg.solve(
        A_test,
        B_test @ U0
    )

    print("\nCN reference solution:")
    print(np.round(expected_cn, 6))

    # Compare the sparse and dense solutions
    assert np.allclose(
        U_cn[1:-1],
        expected_cn,
        atol=1e-12,
        rtol=0
    )

    # Check the boundary values
    assert U_cn[0] == 0
    assert U_cn[-1] == 0

    print("CN one-step test passed.")


    # ----------------------------------------
    # Test 5: Time step rounding
    # ----------------------------------------

    dt_test = 0.00003

    # Check different integer numbers of time steps
    for n in range(1, 101):

        T_test = n * dt_test

        actual_steps, actual_dt = get_time_steps(
            T_test,
            dt_test
        )

        # The number of time steps should not change
        assert actual_steps == n

        # Check the actual time step
        assert np.isclose(
            actual_dt,
            dt_test,
            rtol=1e-12,
            atol=0
        )

    print("\nTime step rounding test passed.")

    print("\nAll basic tests passed.")
