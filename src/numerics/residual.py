from typing import NamedTuple
import numpy as np
from numba import njit

from ..boundaries import (
    VELOCITY_INLET, PRESSURE_OUTLET, SLIP_WALL, NO_SLIP_WALL,
)
from .interpolations import linear_interp, rhie_and_chow_interp
from .gradients import compute_grad_ggnbg, compute_grad_wlsq, FIELD_P


# ------------------------------------------------------------------ #
#                     Residual containers                            #
# ------------------------------------------------------------------ #

class ResidualStats(NamedTuple):
    """Scalar residual statistics for a single equation.

    All three are per-cell scale quantities (i.e. divided by N_cells
    where applicable) so they remain comparable across mesh sizes.
    """
    mean_abs:   float   # mean(|r|)
    RMS:   float   # sqrt(mean(r^2))
    Linf: float   # max(|r|)


class Residuals(NamedTuple):
    """Residual statistics for continuity, x-momentum, and y-momentum."""
    continuity: ResidualStats
    u_momentum: ResidualStats
    v_momentum: ResidualStats


# ------------------------------------------------------------------ #
#                Boundary-face velocity helper                       #
# ------------------------------------------------------------------ #

@njit(cache=True, fastmath=True, inline="always")
def _bc_face_velocity(bt, u_c, v_c, nx, ny, bc_data):
    """Return (u_f, v_f) at a boundary face for the given BC type."""
    if bt == VELOCITY_INLET:
        return bc_data.inlet_u, bc_data.inlet_v
    elif bt == PRESSURE_OUTLET:
        return u_c, v_c                              # zero-gradient
    elif bt == SLIP_WALL:
        un = u_c * nx + v_c * ny
        return u_c - un * nx, v_c - un * ny          # tangential only
    elif bt == NO_SLIP_WALL:
        return 0.0, 0.0
    else:
        raise NotImplementedError(f"BC type {bt} not implemented.")


# ------------------------------------------------------------------ #
#                  Internal: continuity residual                     #
# ------------------------------------------------------------------ #

@njit(parallel=False, cache=True, fastmath=True)
def _compute_continuity_residual(mesh, soln, A_u_inv, A_v_inv, bc_data):
    """
    Net mass flux (outflow) per cell:
        R_c = Σ_{f∈c} (U_f · n_f) · L_f

    Internal faces use Rhie-Chow interpolation; boundary faces use the
    BC-appropriate face velocity. Consistent with assemble_pressure_system.

    Returns (mean_abs, RMS, Linf) as plain floats (Numba-safe).
    """
    u, v, p = soln.u, soln.v, soln.p

    n     = mesh.n_cells
    n_int = mesh.n_internal
    n_bnd = mesh.n_boundary

    gpx, gpy = compute_grad_ggnbg(mesh, u, v, p, bc_data, FIELD_P)

    # ---------- internal face fluxes ---------- #
    int_flux = np.empty(n_int)
    for i in range(n_int):
        cP = mesh.internal_face_cells[i, 0]
        cN = mesh.internal_face_cells[i, 1]
        nx = mesh.internal_face_normals[i, 0]
        ny = mesh.internal_face_normals[i, 1]
        L  = mesh.internal_face_lengths[i]
        fx = mesh.internal_face_centroids[i, 0]
        fy = mesh.internal_face_centroids[i, 1]
        cPx = mesh.cell_centroids[cP, 0]
        cPy = mesh.cell_centroids[cP, 1]
        cNx = mesh.cell_centroids[cN, 0]
        cNy = mesh.cell_centroids[cN, 1]

        dPf = ((fx - cPx) ** 2 + (fy - cPy) ** 2) ** 0.5
        dNf = ((fx - cNx) ** 2 + (fy - cNy) ** 2) ** 0.5

        Au_inv_f = linear_interp(A_u_inv[cP], A_u_inv[cN], dPf, dNf)
        Av_inv_f = linear_interp(A_v_inv[cP], A_v_inv[cN], dPf, dNf)

        u_f, v_f = rhie_and_chow_interp(
            cPx, cPy, cNx, cNy,
            nx, ny, dPf, dNf,
            u[cP], u[cN],
            v[cP], v[cN],
            p[cP], p[cN],
            gpx[cP], gpx[cN],
            gpy[cP], gpy[cN],
            Au_inv_f, Av_inv_f,
        )
        int_flux[i] = (u_f * nx + v_f * ny) * L       # + = P → N

    # ---------- boundary face fluxes ---------- #
    bnd_flux = np.empty(n_bnd)
    for i in range(n_bnd):
        c  = mesh.boundary_face_cells[i]
        bt = mesh.boundary_face_types[i]
        nx = mesh.boundary_face_normals[i, 0]
        ny = mesh.boundary_face_normals[i, 1]
        L  = mesh.boundary_face_lengths[i]

        u_f, v_f = _bc_face_velocity(bt, u[c], v[c], nx, ny, bc_data)
        bnd_flux[i] = (u_f * nx + v_f * ny) * L       # + = outflow

    # ---------- accumulate per cell ---------- #
    residual = np.zeros(n)
    for c in range(n):
        for k in range(mesh.cell_int_face_indptr[c],
                       mesh.cell_int_face_indptr[c + 1]):
            fi   = mesh.cell_int_face_indices[k]
            sign = mesh.cell_int_face_sign[k]         # +1 if cell is P, -1 if N
            residual[c] += sign * int_flux[fi]

        for k in range(mesh.cell_bnd_face_indptr[c],
                       mesh.cell_bnd_face_indptr[c + 1]):
            fi = mesh.cell_bnd_face_indices[k]
            residual[c] += bnd_flux[fi]

    mean_abs   = np.mean(np.abs(residual))
    RMS   = np.sqrt(np.mean(residual ** 2))
    Linf = np.max(np.abs(residual))
    return mean_abs, RMS, Linf


# ------------------------------------------------------------------ #
#                  Internal: x-momentum residual                     #
# ------------------------------------------------------------------ #

@njit(parallel=False, cache=True, fastmath=True)
def _compute_x_momentum_residual(csr, M_u_data, b_u, u):
    """
    Discrete x-momentum residual evaluated at the current velocity:
        r_u = M_u @ u - b_u

    M_u is already scaled by 1/A_cell by build_momentum_matrix, so r_u
    has units of acceleration (m/s²).

    Returns (mean_abs, RMS, Linf) as plain floats (Numba-safe).
    """
    n = u.shape[0]
    r_u = np.empty(n)
    for i in range(n):
        acc = -b_u[i]
        for k in range(csr.indptr[i], csr.indptr[i + 1]):
            acc += M_u_data[k] * u[csr.indices[k]]
        r_u[i] = acc

    mean_abs   = np.mean(np.abs(r_u))
    RMS   = np.sqrt(np.mean(r_u ** 2))
    Linf = np.max(np.abs(r_u))
    return mean_abs, RMS, Linf


# ------------------------------------------------------------------ #
#                  Internal: y-momentum residual                     #
# ------------------------------------------------------------------ #

@njit(parallel=False, cache=True, fastmath=True)
def _compute_y_momentum_residual(csr, M_v_data, b_v, v):
    """
    Discrete y-momentum residual evaluated at the current velocity:
        r_v = M_v @ v - b_v

    Returns (mean_abs, RMS, Linf) as plain floats (Numba-safe).
    """
    n = v.shape[0]
    r_v = np.empty(n)
    for i in range(n):
        acc = -b_v[i]
        for k in range(csr.indptr[i], csr.indptr[i + 1]):
            acc += M_v_data[k] * v[csr.indices[k]]
        r_v[i] = acc

    mean_abs   = np.mean(np.abs(r_v))
    RMS   = np.sqrt(np.mean(r_v ** 2))
    Linf = np.max(np.abs(r_v))
    return mean_abs, RMS, Linf


# ------------------------------------------------------------------ #
#                       Public wrapper                               #
# ------------------------------------------------------------------ #

def compute_residuals(mesh, csr,
                      M_u_data, M_v_data, b_u, b_v,
                      soln, A_u_inv, A_v_inv, bc_data,
                      verbose=False):
    """
    Compute the mean_abs / RMS / Linf residual statistics for:
      - continuity:  r_c = Σ_{f∈c} (U_f · n_f) L_f   (Rhie-Chow internal
                     faces + BC-consistent boundary face velocities)
      - x-momentum:  r_u = M_u @ u - b_u
      - y-momentum:  r_v = M_v @ v - b_v

    Returns
    -------
    Residuals
        NamedTuple with fields `continuity`, `u_momentum`, `v_momentum`;
        each is a `ResidualStats` holding `mean_abs`, `RMS`, `Linf` (floats).
    """
    c_mean_abs, c_RMS, c_Linf = _compute_continuity_residual(mesh, soln, A_u_inv, A_v_inv, bc_data)
    u_mean_abs, u_RMS, u_Linf = _compute_x_momentum_residual(csr, M_u_data, b_u, soln.u)
    v_mean_abs, v_RMS, v_Linf = _compute_y_momentum_residual(csr, M_v_data, b_v, soln.v)

    res = Residuals(
        continuity=ResidualStats(c_mean_abs, c_RMS, c_Linf),
        u_momentum=ResidualStats(u_mean_abs, u_RMS, u_Linf),
        v_momentum=ResidualStats(v_mean_abs, v_RMS, v_Linf),
    )

    if verbose:
        print(f"{'Continuity Residual:':<12s}  "
              f"Mean Absolute = {c_mean_abs:10.3e}   RMS = {c_RMS:10.3e}   Linf = {c_Linf:10.3e}")
        print(f"{'U-momentum Residual:':<12s}  "
              f"Mean Absolute = {u_mean_abs:10.3e}   RMS = {u_RMS:10.3e}   Linf = {u_Linf:10.3e}")
        print(f"{'V-momentum Residual:':<12s}  "
              f"Mean Absolute = {v_mean_abs:10.3e}   RMS = {v_RMS:10.3e}   Linf = {v_Linf:10.3e}")

    return res