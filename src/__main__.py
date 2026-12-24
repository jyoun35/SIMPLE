import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from src.mesh import Mesh
from src.solution import Solution, initialize_soln
from src.boundaries import pack_bc_arrays
from src.helpers import plot_mesh, plot_soln, save_checkpoint
from src.numerics import build_momentum_matrix, assemble_pressure_system, assemble_matrices, predicted_velocity, correct_v_and_p, compute_residuals


# ============================================================ #
#                           INPUTS                             #
# ============================================================ #

A_u_inv = np.zeros(n)
A_v_inv = np.zeros(n)

MESH_FILE = "data/meshes/n4412_225-65.msh"

ITERS = 5000

SAVE_DIR  = "results/TEST"
SAVE_FREQ = 100

PLOT_MESH = False
PLOT_ICS  = False

BOUNDARY_CONDITIONS = {
    "velocity-inlet":  {"u": 34.3, "v": 0.0},
    "pressure-outlet": {"p": 101325.0},
    "slip-wall":       {},
    "no-slip-wall":    {},
}

INITIAL_CONDITIONS = {"u": 34.3, "v": 0.0, "p": 101325.0}

TRANS_PROPS = {"mu": 1.79e-5, "rho": 1.0}

URF = {
    "alpha-u": [0, 1000, 0.2, 0.4],
    "alpha-v": [0, 1000, 0.2, 0.4],
    "alpha-p": [0, 1000, 0.1, 0.2],
}

# ============================================================ #
#                            SETUP                             #
# ============================================================ #

# read-in mesh
mesh = Mesh(filename=MESH_FILE)    
mesh_data = mesh.to_arrays()            
csr = mesh.csr_pattern           
n = len(mesh)                  
if PLOT_MESH: plot_mesh(mesh) 

# initialize solution
bc_data = pack_bc_arrays(BOUNDARY_CONDITIONS)                   
soln = initialize_soln(ICs=INITIAL_CONDITIONS, mesh=mesh)    
if PLOT_ICS: plot_soln(mesh, soln, title="Initial Solution") 

# helper function to compute URF
def _linear_urf(it, spec):
    start, end, v0, v1 = spec
    if it <= start: return v0
    if it >= end: return v1
    return v0 + (it - start) * (v1 - v0) / (end - start)


# ============================================================ #
#                          MAIN LOOP                           #
# ============================================================ #

residual_hist = [] 

for iter in range(ITERS):
    
    iter_start = time.perf_counter()

    print(f"------------------- Iteration {iter} -------------------")

    alpha_u = _linear_urf(iter, URF["alpha-u"])
    alpha_v = _linear_urf(iter, URF["alpha-v"])
    alpha_p = _linear_urf(iter, URF["alpha-p"])


    # [STEP 0] discretize the incompressible N-S eqns
    M_u_data, M_v_data, b_u, b_v = build_momentum_matrix(
        iter, 
        mesh_data, 
        csr, 
        soln,
        TRANS_PROPS["mu"], 
        bc_data,
        A_u_inve,
        A_v_inv,
    )

    # [STEP 1a] split M into A (diagonal) and H (off-diagonal)
    A_u_inv, A_v_inv, H_u, H_v = assemble_matrices(mesh_data, csr, M_u_data, M_v_data, soln)

    # [STEP 1b] intermediate velocity U* = A⁻¹ (H + b)
    U_star_u, U_star_v = predicted_velocity(A_u_inv, A_v_inv, H_u, H_v, b_u, b_v,)

    # [STEP 2] pressure correction p' via ∇⋅(A⁻¹ ∇p') = ∇⋅U*
    L_data, b_p = assemble_pressure_system(
        mesh_data, 
        csr, 
        A_u_inv, A_v_inv, 
        soln.p, 
        U_star_u, U_star_v, 
        bc_data,
    )
    L_csr = sp.csr_matrix((L_data, csr.indices.copy(), csr.indptr.copy()), shape=(n, n))        
    p_prime = spsolve(L_csr, b_p)

    # [STEP 3] correct velocity and pressure
    u_new, v_new, p_new = correct_v_and_p(
        mesh_data,
        soln.u, soln.v, soln.p,
        U_star_u, U_star_v,
        A_u_inv, A_v_inv, p_prime,
        alpha_u, alpha_v, alpha_p, bc_data,
    )

    # [STEP 4] update the solution state
    soln = Solution(u=u_new, v=v_new, p=p_new)

    # [STEP 5] store iteration residuals and elapsed time
    res = compute_residuals(
        mesh_data, csr,
        M_u_data, M_v_data, b_u, b_v,
        soln, A_u_inv, A_v_inv, bc_data,
        verbose=True,
    )

    iter_end = time.perf_counter()
    iter_time = iter_end - iter_start

    residual_hist.append([
        iter, iter_time,
        res.continuity.mean_abs, res.continuity.RMS, res.continuity.Linf,
        res.u_momentum.mean_abs, res.u_momentum.RMS, res.u_momentum.Linf,
        res.v_momentum.mean_abs, res.v_momentum.RMS, res.v_momentum.Linf,
    ])
 
    # [STEP 6] store iteration residuals and elapsed time
    if iter % SAVE_FREQ == 0: 
        save_checkpoint(SAVE_DIR, iter, soln, residual_hist)
        plot_soln(iter, mesh, soln.u, title="u-velocity", x_lim=[-0.25, 1.25], y_lim=[-0.5, 0.5], SHOW_FIG=False, SAVE_FIG=True, SAVE_DIR=SAVE_DIR)
        plot_soln(iter, mesh, soln.v, title="v-velocity", x_lim=[-0.25, 1.25], y_lim=[-0.5, 0.5], SHOW_FIG=False, SAVE_FIG=True, SAVE_DIR=SAVE_DIR)
        plot_soln(iter, mesh, soln.p, title="pressure",   x_lim=[-0.25, 1.25], y_lim=[-0.5, 0.5], SHOW_FIG=False, SAVE_FIG=True, SAVE_DIR=SAVE_DIR)
