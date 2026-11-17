from dataclasses import dataclass

import numpy as np


@dataclass
class Solution:
    """Container for the cell-centered velocity and pressure fields."""
    u: np.ndarray
    v: np.ndarray
    p: np.ndarray
    nu_tilde: np.ndarray
    nu_t: np.ndarray


def initialize_soln(ICs, TPROPs, mesh):
    """Initialize a uniform u, v, p field based on specified initial conditions."""
    n_cells = mesh.n_cells

    u = np.full(n_cells, ICs["u"])
    v = np.full(n_cells, ICs["v"])
    p = np.full(n_cells, ICs["p"])

    freestream_nu_tilde = ICs["X"] * TPROPs["mu"]
    nu_tilde = np.full(n_cells, freestream_nu_tilde)

    nu_t = np.full(n_cells, 0) # initialize to zero (will be overwritten by nu_tilde in solver loop)

    solution = Solution(
        u=u, 
        v=v, 
        p=p,
        nu_tilde=nu_tilde,
        nu_t=nu_t
    )

    return solution


def load_soln(file):
    """Load a solution from a saved .npz checkpoint."""
    data = np.load(file)

    solution = Solution(
        u=data["u"],
        v=data["v"],
        p=data["p"],
        nu_tilde=data["nu_tilde"],
        nu_t=data["nu_t"]
    )

    return solution