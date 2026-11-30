from collections import namedtuple
import numpy as np
from scipy import sparse
from functools import reduce
from itertools import combinations

Dimension = namedtuple(
    "Dimension", ["low", "high", "num_divs", "low_robin", "high_robin"]
)
BoxDomain = namedtuple("BoxDomain", ["dimensions"])


def get_df(domain: BoxDomain):
    return np.prod(
        [
            dim.num_divs
            - 1
            + int(dim.low_robin is not None)
            + int(dim.high_robin is not None)
            for dim in domain.dimensions
        ]
    )


def dim_size(dim: Dimension):
    return (
        dim.num_divs
        + int(dim.low_robin is not None)
        + int(dim.high_robin is not None)
        - 1
    )


def cell_width(dim: Dimension):
    return (dim.high - dim.low) / dim.num_divs


def lapl_1d_component(dim: Dimension, conv_param=-1.0):
    interior_size = dim.num_divs - 1
    full_size = dim_size(dim)
    h = cell_width(dim)

    return sparse.block_array(
        (
            [
                [
                    sparse.csr_array(
                        (
                            [2.0 * (conv_param - h * dim.low_robin), 2.0],
                            [0, 1],
                            [0, 2],
                        ),
                        shape=(1, full_size),
                    )
                ]
            ]
            if dim.low_robin is not None
            else [[None]]
        )
        + (
            [
                [
                    sparse.diags_array(
                        [2.0 * conv_param, 1.0, 1.0],
                        offsets=np.array([0, 1, -1]) + int(dim.low_robin is not None),
                        shape=(interior_size, full_size),
                    )
                ]
            ]
        )
        + (
            [
                [
                    sparse.csr_array(
                        (
                            [2.0 * (conv_param - h * dim.high_robin), 1.0],
                            [full_size - 1, full_size - 2],
                            [0, 2],
                        ),
                        shape=(1, full_size),
                    )
                ]
            ]
            if dim.high_robin is not None
            else [[None]]
        )
    )


def lapl_mat(dom: BoxDomain, adj_weight=1.0) -> sparse.csc_array:
    dims = dom.dimensions
    num_dims = len(dims)
    if num_dims == 0:
        raise ValueError("number of dimensions should be positive")

    if num_dims == 1 and adj_weight != 1.0:
        raise ValueError("adjacent weight must be 1.0 when 1D")

    if adj_weight == "bilapl_err":
        adj_weight = (4 - num_dims) / 3

    hs = np.array([cell_width(dim) for dim in dom.dimensions])

    if adj_weight == 1.0:
        return reduce(
            sparse.kronsum,
            (
                1 / (h * h) * lapl_1d_component(dim)
                for h, dim in reversed(list(zip(hs, dims)))
            ),
        )

    h = np.mean(hs)
    if not np.allclose(hs, h):
        raise ValueError(
            "dimensions must have the same cell width if adjacent weight not 1.0"
        )

    conv_param = adj_weight / (1.0 - adj_weight)
    total_size = reduce(int.__mul__, map(dim_size, dom.dimensions), 1)
    return (
        2
        * (num_dims - 1)
        / ((1 - adj_weight))
        * (
            sum(
                reduce(
                    sparse.kron,
                    (
                        (
                            lapl_1d_component(dim, conv_param)
                            if i in pair
                            else sparse.eye(dim_size(dim))
                        )
                        for i, dim in enumerate(dom.dimensions)
                    ),
                )
                for pair in combinations(range(num_dims), 2)
            )
            - 2 * num_dims * (num_dims - 1) / (1 - adj_weight) ** 2 * sparse.eye(total_size)
        )
    )
