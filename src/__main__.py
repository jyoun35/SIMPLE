from src.boundaries import *
from src.mesh import Mesh
from src.solution import *
from src.helpers import *

import numpy as np

# ============================================================ #
#                           INPUTS                             #
# ============================================================ #

MESH_FILE = "data\\meshes\\flat_plate_for_SA_validation.msh"

ITERS = 500
NON_ORTHO_CORRECTION_ITERS = 0

SAVE_DIR = "results\\flat_plate_SA_validation"
SAVE_FREQ = 10

PLOT_MESH = False

BOUNDARY_CONDITIONS = {
    "velocity-inlet": {
        "u": 68.06 * np.cos(np.deg2rad(0)),  # x-comopnent of inlet velocity [m/s]
        "v": 68.06 * np.sin(np.deg2rad(0)),  # y-component of inlet velocity [m/s]
        "X": 3,                              # modified turbulent viscosity ratio [-]
    },
    "pressure-outlet": {
        "p": 101325.0                        # outlet pressure [Pa]
    },
    "slip-wall": {
    },
    "no-slip-wall":{
    }
}

INITIAL_CONDITIONS = {
    "u": 68.06 * np.cos(np.deg2rad(0)),     # x-component of velocity [m/s]
    "v": 68.06 * np.sin(np.deg2rad(0)),     # y-component of velocity [m/s]
    "p": 101325.0,                          # pressure [Pa]
    "X": 3,                                 # modified turbulent viscosity ratio [-]
}

TRANS_PROPS = {
    "mu": 1.79e-5,  # [kg/(m·s)]
}

URF = {
    # name: [start iter, end iter, start value, end value]
    "alpha-u": [0, 1000, 0.4, 0.6],
    "alpha-v": [0, 1000, 0.4, 0.6],
    "alpha-p": [0, 1000, 0.2, 0.4],
    "alpha-nu_tilde": [0, 1000, 0.5, 0.7],
}


# ============================================================ #
#                            SETUP                             #
# ============================================================ #

# mesh + geometric quantities
mesh = Mesh(filename=MESH_FILE, plot=PLOT_MESH)

# processed boundary-condition objects (dict: name -> BoundaryCondition)
BCs = process_boundaries(BOUNDARY_CONDITIONS, TRANS_PROPS)

# initial condition
soln = initialize_soln(INITIAL_CONDITIONS, TRANS_PROPS, mesh)

# soln_file = "results\\{folder_name}\\solution_iter_{iteration}.npz"
# soln = load_soln(soln_file)

# ============================================================ #
#                          MAIN LOOP                           #
# ============================================================ #

for iter in range(ITERS):

    print(f"------------------- Iteration {iter + 1} -------------------")

    # [STEP 0] discretize the incompressible RANS eqns
    M_u, M_v, b_u, b_v = build_momentum_matrix(
        iter,
        mesh,
        soln,
        TRANS_PROPS["mu"],
        BCs,
        A_u_inv if iter > 0 else None,
        A_v_inv if iter > 0 else None,
    )

    # [STEP 1a] split M into A (diagonal) and H (off-diagonal)
    A_u_inv, A_v_inv, H_u, H_v = assemble_matrices(M_u, M_v, soln)

    # [STEP 1b] intermediate velocity U* = A⁻¹ (H + b)
    U_star_u, U_star_v = predicted_velocity(A_u_inv, A_v_inv, H_u, H_v, b_u, b_v)

    # [STEP 2] pressure correction p' via ∇⋅(A⁻¹ ∇p') = ∇⋅U*
    p_prime = pressure_correction(
        mesh,
        A_u_inv, A_v_inv,
        soln.p,
        U_star_u, U_star_v,
        BCs=BCs,
        corr_iters=NON_ORTHO_CORRECTION_ITERS,
    )

    # [STEP 3] correct velocity and pressure
    u_new, v_new, p_new = correct_v_and_p(
        iter,
        mesh,
        soln.u, soln.v, soln.p,
        U_star_u, U_star_v,
        A_u_inv, A_v_inv,
        p_prime,
        URF=URF,
        BCs=BCs,
    )

    # [STEP 4] update the solution state
    soln.u = u_new
    soln.v = v_new
    soln.p = p_new

    # [STEP 5] solve for change in modified diffusivity
    soln, nu_tilde_res = solve_sa_transport_eqn(
        iter,
        mesh,
        soln,
        TRANS_PROPS["mu"],
        BCs,
        URF,
        A_u_inv if iter > 0 else None,
        A_v_inv if iter > 0 else None,
    )

    # save checkpoint (plots + .npz) if specified
    if (iter + 1) % SAVE_FREQ == 0:
        plot_soln = True
        save_dir = SAVE_DIR
        plot_law_of_the_wall(iter+1, mesh, soln, x_eval=1.5, nu=TRANS_PROPS["mu"]/1, SAVE_DIR=save_dir)
        save_soln(soln, iter+1, SAVE_DIR)
    else:
        plot_soln = False
        save_dir = None

    # process nu_tilde residual for the updated solution
    sa_res_history = process_nu_tilde_residual(
        iter+1, 
        mesh, 
        soln, 
        nu_infty=TRANS_PROPS["mu"]/1,
        nu_tilde_residual=nu_tilde_res, 
        PLOT_SOLN=plot_soln,
        SAVE_DIR=save_dir,
    )    