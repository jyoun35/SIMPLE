import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.collections import PolyCollection

# ============================================================ #
#                            PLOTS                             #
# ============================================================ #

def plot_mesh(mesh):
    """
    Plot the mesh with labels for boundaries.
    """

    # initialize plot
    fig, ax = plt.subplots(figsize=(8,6))

    # plot the nodes of each of the quad cells
    for cell in mesh.cells:
        pts = mesh.node_coords[cell]
        pts = np.vstack([pts, pts[0]])
        ax.plot(pts[:,0], pts[:,1], 'k-', linewidth=0.5)

    # plot and label the boundary faces
    if mesh.boundary_faces:

        # extract boundary name
        boundary_name = list(set(boundary_face[3] for boundary_face in mesh.boundary_faces))

        # assign colors to boundaries
        color_cycle = ['red','blue','green','orange','purple','cyan','magenta']
        colour_map = {name: color_cycle[i % len(color_cycle)] for i, name in enumerate(boundary_name)}

        # plot each boundary face
        for face in mesh.boundary_faces:
            node_1, node_2, _, name = face
            pts = mesh.node_coords[[node_1, node_2]]
            ax.plot(pts[:,0], pts[:,1], color=colour_map.get(name, 'black'), linewidth=2.5, label=name)

        # remove duplicate legend labels
        handles, labels = ax.get_legend_handles_labels()
        unique_labels = dict(zip(labels, handles))

        # show unique legend labels
        if unique_labels: ax.legend(unique_labels.values(), unique_labels.keys())

    # set up the plot
    ax.set_aspect('equal')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_title(f'Mesh: {mesh.filename}')
    plt.tight_layout()
    plt.show()


def plot_law_of_the_wall(iter, mesh, soln, x_eval, nu, SAVE_DIR=None):
    """
    Extracts a (y+, U+) profile at a specified x-location and plots against theoretical Law of the Wall.
    """

    # create directory to save results
    os.makedirs(SAVE_DIR, exist_ok=True)

    # extract cell centroids
    x_c = mesh.cell_centroids[:, 0]
    y_c = mesh.wall_distance # for flat plate, this is just the y-distance

    # find the 'x_c' closest to 'x_eval'
    x_station = x_c[np.argmin(np.abs(x_c - x_eval))]
    
    # grab all cells in that vertical column (within tolerance)
    mask = np.abs(x_c - x_station) < 1e-5
    col_idx = np.where(mask)[0]
    col_idx = col_idx[np.argsort(y_c[col_idx])]

    # calculate wall shear stress (tau_w) and friction velocity (u_tau) [use first cell from wall]
    first_cell = col_idx[0]
    y_1 = y_c[first_cell]
    u_1 = soln.u[first_cell]
    
    # tau_wall = nu * (du/dy)_wall [within viscous sub-layer]
    dudy_wall = u_1 / y_1 
    tau_wall = nu * dudy_wall
    u_tau = np.sqrt(tau_wall)

    # calculate 'y+' and 'U+' for the entire vertical column
    y_plus_soln = (y_c[col_idx] * u_tau) / nu
    u_plus_soln = soln.u[col_idx] / u_tau

    # print diagnostics of the 'U+' vs 'y+' profile
    print(f"=== LAW OF WALL DIAGNOSTICS at x={x_station:.4f} ===")
    print(f"  y_1 (first cell height) = {y_1:.6e} m")
    print(f"  u_1 (first cell velocity) = {u_1:.4f} m/s")
    print(f"  u_tau = {u_tau:.4f} m/s")
    print(f"  y+ at first cell = {y_plus_soln[0]:.2f}")
    print(f"  y+ at last cell  = {y_plus_soln[-1]:.2f}")
    print(f"  nu_tilde max = {soln.nu_tilde.max():.4e} m^2/s")
    print(f"  nu_tilde max / nu = {soln.nu_tilde.max()/nu:.1f}")
    print(f"  nu_t max = {soln.nu_t.max():.4e} m^2/s")
    print(f"  nu_t max / nu = {soln.nu_t.max()/nu:.1f}")
    print(f"  mu_eff max / mu = {(soln.nu_t.max() + nu)/nu:.1f}")

    # limits for 'U+' and 'y+' curves
    y_plus_max = 500
    U_plus_max = 30

    # filter solution for y+ <= y_plus_max
    mask = y_plus_soln <= y_plus_max
    y_plus_soln = y_plus_soln[mask]
    u_plus_soln = u_plus_soln[mask]

    # extract theoretical curves
    y_plus_theory = np.linspace(0.1, y_plus_max*1.1, y_plus_max*10)
    U_plus_viscous = y_plus_theory                                  # linear viscous sublayer
    U_plus_log = (1 / 0.41) * np.log(y_plus_theory) + 5.0           # lograithmic law of the wall

    # plot solution and theoretical curves
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(y_plus_soln, u_plus_soln, 'r-o', markersize=5, label=f"Solution @ x={x_station:.2f} m")      # solution profile
    ax.plot(y_plus_theory, U_plus_viscous, 'g-', label=r"Viscous Sublayer: $U^+ = y^+$")
    ax.plot(y_plus_theory, U_plus_log, 'b-',label=r"Log Law: $U^+ = \frac{1}{0.41}\ln(y^+) + 5.0$")

    ax.set_xscale("log")
    ax.set_xlim(0.1, y_plus_max)
    ax.set_ylim(0, U_plus_max)

    ax.set_xlabel(r"$y^+$", fontsize=12)
    ax.set_ylabel(r"$U^+$", fontsize=12)
    ax.set_title("Law of the Wall Validation", fontsize=14)

    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")

    plt.tight_layout()

    # save the plot    
    save_path = os.path.join(SAVE_DIR, f"sa_law_of_the_wall_iter_{iter:06d}.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig) 


# ============================================================ #
#                       SAVE SOLUTION                          #
# ============================================================ #

def save_soln(soln, iter, SAVE_DIR):
    """
    Save the solution as a .npz file.
    """

    os.makedirs(SAVE_DIR, exist_ok=True)

    np.savez(
        os.path.join(SAVE_DIR, f"solution_iter_{iter:06d}.npz"),
        u=soln.u, v=soln.v, p=soln.p, nu_tilde=soln.nu_tilde, nu_t=soln.nu_t
    )

    print(f"Saved solution at iteration {iter}\n")


# ============================================================ #
#                     NU_TILDE RESIDUAL                        #
# ============================================================ #

def process_nu_tilde_residual(iter, mesh, soln, nu_infty, nu_tilde_residual, PLOT_SOLN, SAVE_DIR=None):
    """
    Prints the norms of the SA residual and saves .png of nu_tilde/nu_infty if specified.
    """
    
    # compute the norms of the nu_tilde residual
    max_res = np.max(np.abs(nu_tilde_residual))       # L_infinity norm (max residual)
    L1_res  = np.sum(np.abs(nu_tilde_residual))       # L1 norm (sum of absolute residuals)
    L2_res  = np.linalg.norm(nu_tilde_residual)       # L2 norm (Euclidean)
    
    results = [max_res, L1_res, L2_res]

    # print results to console
    print(
        f"SA nu_tilde Residual (Iter {iter}):\n",
        f"  L_inf = {max_res:.4e}\n",
        f"  L1    = {L1_res:.4e}\n",
        f"  L2    = {L2_res:.4e}\n"
    )

    # plot solution if specified
    if PLOT_SOLN:
        
        # get quad cells for plotting
        quads = [mesh.node_coords[cell] for cell in mesh.cells]
        
        # initialize figure
        soln_fig, soln_ax = plt.subplots(figsize=(8, 5))
        
        # create PolyCollection
        c = PolyCollection(quads, array=soln.nu_t/nu_infty, cmap="jet", edgecolors="none", clim=(0, 300))   
        soln_ax.add_collection(c)

        # plot details
        soln_ax.set_xlim(0, 2)
        soln_ax.set_ylim(0, 0.05)
        soln_ax.autoscale_view() 

        soln_ax.set_xlabel("x [m]")
        soln_ax.set_ylabel("y [m]")
        soln_ax.set_title(f"$\\mu_t$/$\\mu_\\infty$ Solution - Iter {iter}")
        
        soln_fig.colorbar(c, ax=soln_ax, label="$\\mu_t$/$\\mu_\\infty$ [-]")

    # save plotted solution if specified
    if SAVE_DIR is not None:

        # create directory if it does not exist
        os.makedirs(SAVE_DIR, exist_ok=True)
        
        # save the iteration solution figure
        plt.tight_layout()
        save_path = os.path.join(SAVE_DIR, f"sa_soln_iter_{iter:06d}.png")
        soln_fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(soln_fig)    

    return results