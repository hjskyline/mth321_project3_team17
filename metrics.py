import numpy as np


# Calculate the discrete L2 error
def l2_error(U, U_exact, h):

    # Only use the interior nodes
    error = U[1:-1] - U_exact[1:-1]

    return np.sqrt(h * np.sum(error**2))


# Calculate the maximum absolute error
def linf_error(U, U_exact):

    error = np.abs(U - U_exact)

    return np.max(error)


# Calculate the observed convergence order
def convergence_order(error_old, error_new,
                      step_old, step_new):

    return np.log(error_old / error_new) / \
        np.log(step_old / step_new)
