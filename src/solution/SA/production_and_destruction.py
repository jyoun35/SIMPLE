import numpy as np
from . import constants
import numpy as np

from .helpers import compute_vorticity


def construct_production_arrays(mesh, soln, nu, BCs):
    """
    Construct the production term for the Spalart-Allmaras transport equation
    - corresponds to Eq. (15) and the Jacobian of the production term (P_prime) in the original paper
    - returns the explicit operator (RHS) and Jacobian term
    """

    n_cells = mesh.n_cells # number of cells

    # initialize arrays for production terms (note: the term is local so an array is sufficient)
    P       = np.zeros(n_cells)
    P_prime = np.zeros(n_cells)
    P_full  = np.zeros(n_cells)
    
    # extract current solution
    u = soln.u
    v = soln.v
    p = soln.p
    nu_tilde = soln.nu_tilde

    # compute vorticity
    W_mag = compute_vorticity(mesh, soln, BCs)
    
    # loop over all cells 
    for cell in range(n_cells):

        nu_tilde_cell = nu_tilde[cell]
        wall_distance = mesh.wall_distance[cell]
        X = nu_tilde_cell / nu
        
        f_v1 = X**3 / (X**3 + constants.cnu1**3) # Eq. (7) in original paper
        f_v2 = 1 - (X / (1 + X*f_v1))            # Eq. (8) in original paper

        f_t2 = constants.ct3 * np.exp(-constants.ct4 * X**2) # Eq. (10) in original paper

        S = W_mag[cell]
        S_tilde = S + (nu_tilde_cell * f_v2)/(constants.kappa**2 * wall_distance**2) # Eq. (8) in original paper

        # compute explicit production term
        P[cell]      = constants.cb1 * (1 - f_t2) * S_tilde
        P_full[cell] = P[cell] * nu_tilde_cell # Eq. (15) in original paper

        # compute Jacobian of production term 
        term_1_P_prime = ((2 * constants.ct4 * X) / nu) * f_t2 * S_tilde
        term_2_P_prime = (1 - f_t2) / (constants.kappa**2 * wall_distance**2)
        term_3_P_prime = f_v2 - (nu_tilde_cell / (nu * (1 + X * f_v1)**2)) * (1 - (3 * X**4 * constants.cnu1**3)/(X**3 + constants.cnu1**3)**2)

        P_prime[cell] = constants.cb1 * (term_1_P_prime + term_2_P_prime * term_3_P_prime)

    return P, P_prime, P_full
    

def construct_destruction_arrays(mesh, soln, nu, BCs):
    """
    Construct the destruction term for the Spalart-Allmaras transport equation
    - corresponds to Eq. (16) and the Jacobian of the destruction term (D_prime) in the original paper
    - returns the explicit operator (RHS) and Jacobian term
    """

    n_cells = mesh.n_cells # number of cells

    # initialize arrays for destruction terms (note: the term is local so an array is sufficient)
    D       = np.zeros(n_cells)
    D_prime = np.zeros(n_cells)
    D_full  = np.zeros(n_cells)

    # extract current solution
    u = soln.u
    v = soln.v
    p = soln.p
    nu_tilde = soln.nu_tilde

    # compute vorticity
    W_mag = compute_vorticity(mesh, soln, BCs)

    # loop over all cells 
    for cell in range(n_cells):

        nu_tilde_cell = nu_tilde[cell]
        wall_distance = mesh.wall_distance[cell]
        X = nu_tilde_cell / nu 

        f_v1 = X**3 / (X**3 + constants.cnu1**3) # Eq. (7) in original paper
        f_v2 = 1 - (X / (1 + X*f_v1))            # Eq. (8) in original paper

        f_t2 = constants.ct3 * np.exp(-constants.ct4 * X**2) # Eq. (10) in original paper

        S = W_mag[cell]
        S_tilde = S + (nu_tilde_cell * f_v2)/(constants.kappa**2 * wall_distance**2) # Eq. (8) in original paper
        S_tilde = max(S_tilde, 1e-12)                                                # safeguard for positivity

        r = nu_tilde_cell / (S_tilde * constants.kappa**2 * wall_distance**2)        # Eq. (5) in original paper
        r_capped = min(r, 10)                                                        # cap 'r' to prevent overflow

        g = r_capped + constants.cw2 * (r_capped**6 - r_capped)                      # Eq. (6) in original paper
        f_w = g * ((1 + constants.cw3**6) / (g**6 + constants.cw3**6))**(1/6)        # Eq. (6) in original paper

        # compute explicit destruction term
        term_1_D_full = (constants.cw1 * f_w) - (constants.cb1 / constants.kappa**2) * f_t2
        term_2_D_full = (nu_tilde_cell / wall_distance**2)
        
        D[cell]      = term_1_D_full * term_2_D_full
        D_full[cell] = D[cell] * nu_tilde_cell          # Eq. (16) in original paper
        
        # dfv2/dv
        dfv2_dv = - (1 - (3 * X**4 * constants.cnu1**3) / ((X**3 + constants.cnu1**3)**2)) / (nu * (1 + X * f_v1)**2)
        
        # dS_tilde/dv
        dS_tilde_dv = (1 / (constants.kappa**2 * wall_distance**2)) * (f_v2 + nu_tilde_cell * dfv2_dv)

        # dr/dv
        term1_r = 1 / (S_tilde * constants.kappa**2 * wall_distance**2)
        term2_r = (nu_tilde_cell / (S_tilde**2 * constants.kappa**2 * wall_distance**2)) * dS_tilde_dv
        dr_dv = term1_r - term2_r

        # dg/dr
        dg_dr = (1 - constants.cw2) + 6 * constants.cw2 * r_capped**5

        # dfw/dg
        cw3_6 = constants.cw3**6
        dfw_dg = (cw3_6 * (1 + cw3_6)**(1/6)) / ((g**6 + cw3_6)**(7/6))

        # dfw/dv (with r > 10 cutoff)
        if r > 10: dfw_dv = 0
        else: dfw_dv = dfw_dg * dg_dr * dr_dv

        # df_t2/dv
        df_t2_dv = - (2 * constants.ct4 * X / nu) * f_t2

        # compute Jacobian of destruction term         
        term_1_D_prime = (constants.cw1 * dfw_dv + (constants.cb1 / constants.kappa**2) * df_t2_dv) * (nu_tilde_cell / wall_distance**2)
        term_2_D_prime = (1 / wall_distance**2) * (constants.cw1 * f_w - (constants.cb1 / constants.kappa**2) * f_t2)
        
        D_prime[cell] = term_1_D_prime + term_2_D_prime

    return D, D_prime, D_full
