from typing import NamedTuple
import numpy as np


# Description: this is a NamedTuple class that holds all the info for the solution; it holds a field for each solution variable
class Solution(NamedTuple):
    """Cell-centred velocity and pressure fields."""
    u: np.ndarray
    v: np.ndarray
    p: np.ndarray


# Description: function that initializes the solution arrays allocating an array for each field of the object
def initialize_soln(ICs, mesh):

    n = mesh.n_cells # number of cells

    # create and return an object that is an instance of the Solution class (holds an array for each solution variable and can be called by name e.g. 'solution.u')
    return Solution(
        u = np.full(n, float(ICs["u"])),
        v = np.full(n, float(ICs["v"])),
        p = np.full(n, float(ICs["p"])),
    )

# Description: loads a .npz file containing the solution that is passed into it then creates and returns a Solution object
def load_soln(path):

    data = np.load(path) # load solution from the .npz file
    
    return Solution(u=data["u"], v=data["v"], p=data["p"]) # create the solution object of the loaded solution then return