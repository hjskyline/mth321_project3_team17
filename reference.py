import numpy as np


# Initial temperature distribution
def initial_condition(x):
    return np.sin(np.pi * x)


# Exact solution for the constant-coefficient case
def exact_constant(x, t):
    return np.exp(-np.pi**2 * t) * np.sin(np.pi * x)


# Manufactured solution for the variable-coefficient case
def exact_manufactured(x, t):
    return np.exp(-t) * np.sin(np.pi * x)


# Source term obtained from the manufactured solution
def manufactured_source(x, t, alpha):

    # Calculate the diffusion coefficient
    kappa = 1.0 + alpha * x

    # Calculate the derivatives of the exact solution
    u_t = -np.exp(-t) * np.sin(np.pi * x)

    u_x = np.pi * np.exp(-t) * np.cos(np.pi * x)

    u_xx = -np.pi**2 * np.exp(-t) * np.sin(np.pi * x)

    # Calculate the spatial term (kappa * u_x)_x
    spatial_term = alpha * u_x + kappa * u_xx

    # Rearrange the PDE to obtain the source term
    f = u_t - spatial_term

    return f
