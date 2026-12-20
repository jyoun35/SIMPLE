from typing import NamedTuple


# ------------------------------------------------------------------ #
#                    Boundary Condition Type IDs                     #
# ------------------------------------------------------------------ #

# mapping that associates each boundary condition type to an integer
VELOCITY_INLET  = 0
PRESSURE_OUTLET = 1
SLIP_WALL       = 2
NO_SLIP_WALL    = 3

# create dictionary for mapping BC to 'int' 
# - key: BC type name
# - value: 'int' denoting the BC type
BC_NAME_TO_ID = {
    "velocity-inlet": VELOCITY_INLET,
    "pressure-outlet": PRESSURE_OUTLET,
    "slip-wall":      SLIP_WALL,
    "no-slip-wall":   NO_SLIP_WALL,
}

# reverse the dictionary i.e. mapping from 'int' representing BC to 'int'
# - key: 'int' denoting the BC type
# - value: BC type name
BC_ID_TO_NAME = {ID: NAME for NAME, ID in BC_NAME_TO_ID.items()}

# Note:
# - can now call by BC name to get according 'int' -> BC_NAME_TO_ID["slip-wall"]=2
# - will import these dictionary into other functions to be used


# ------------------------------------------------------------------ #
#                   Boundary Scalar Parameters                       #
# ------------------------------------------------------------------ #

# Description: this is a NamedTuple class that holds all the info related to boundaries
class BCArrays(NamedTuple):
    """Scalar BC parameters passed to every kernel."""

    inlet_u:  float
    inlet_v:  float
    outlet_p: float


# Description: creates an instance of the BCArrays class built on user-specified BC information
def pack_bc_arrays(user_bcs):
    """Turn the user's dict into a BCArrays NamedTuple."""

    # Note:
    # - '.get(key, default_value)' is a Python dictionary method that retrieves the value (which is another dictionary) associated with the key
    # - 'user_bcs' is a nested dictionary
    # - if we did 'outlet = user_bcs.get("pressure-outlet", {})' it returns the "pressure-outlet" value or default if its not specified      
    inlet  = user_bcs.get("velocity-inlet",  {}) 
    outlet = user_bcs.get("pressure-outlet", {})

    # returns an instance of BCArrays NamedTuple class
    return BCArrays(
        inlet_u  = float(inlet.get("u", 0.0)),
        inlet_v  = float(inlet.get("v", 0.0)),
        outlet_p = float(outlet.get("p", 0.0)),
    )