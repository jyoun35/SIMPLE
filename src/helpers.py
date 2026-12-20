import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.collections import PolyCollection


# ============================================================ #
#                            PLOTS                             #
# ============================================================ #

def plot_mesh(mesh):
    from .boundaries import BC_ID_TO_NAME

    fig, ax = plt.subplots(figsize=(8, 6))
    coords  = mesh.node_coords

    for cell in mesh.cells:
        pts = coords[list(cell) + [int(cell[0])]]
        ax.plot(pts[:, 0], pts[:, 1], 'k-', linewidth=0.5)

    colors = {0: "red", 1: "blue", 2: "green", 3: "orange"}
    for i in range(mesh.n_boundary):
        n1 = mesh.boundary_face_nodes[i, 0]
        n2 = mesh.boundary_face_nodes[i, 1]
        bt = mesh.boundary_face_types[i]
        pts = coords[[n1, n2]]
        ax.plot(pts[:, 0], pts[:, 1], color=colors.get(bt, 'black'),
                linewidth=2.5, label=BC_ID_TO_NAME[bt])

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax.legend(unique.values(), unique.keys())

    ax.set_aspect('equal')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_title(f'Mesh: {mesh.filename}')
    plt.tight_layout()
    plt.show()


def plot_soln(iter, mesh, soln_field, 
             x_lim=None, y_lim=None, cbar_lim=None,
             cmap="coolwarm", edgeColors="none",
             aspect="equal", title="Solution",
             SHOW_FIG=False, SAVE_FIG=False, SAVE_DIR=None):

    quads = [mesh.node_coords[cell] for cell in mesh.cells]

    fig, ax = plt.subplots(figsize=(9, 4))

    c = PolyCollection(quads, array=soln_field, cmap=cmap, edgecolors=edgeColors)

    if cbar_lim is not None: c.set_clim(cbar_lim)

    ax.add_collection(c)

    if x_lim is not None: ax.set_xlim(x_lim)
    if y_lim is not None: ax.set_ylim(y_lim)

    ax.set_aspect(aspect)
    ax.set_title(title)

    fig.colorbar(c, ax=ax, label="|U|")

    plt.tight_layout()
    
    if SHOW_FIG: plt.show()
    if SAVE_FIG:fig.savefig(f"{SAVE_DIR}//soln_{title}_iter_{iter:06d}.png", dpi=300, bbox_inches="tight")

    plt.close(fig)

# ============================================================ #
#                         CHECKPOINTS                          #
# ============================================================ #

def save_checkpoint(save_dir, iter, soln, residual_hist):
    os.makedirs(save_dir, exist_ok=True)

    # save the solutoin
    np.savez(file=os.path.join(save_dir, f"solution_iter_{iter:06d}.npz"), 
             u=soln.u, 
             v=soln.v, 
             p=soln.p
            )

    # save the residual history
    np.savetxt(os.path.join(save_dir, "residual_history.csv"), 
                np.array(residual_hist),
                delimiter=",",
                header="" \
                "Iteration,Elapsed_Time," \
                "continuity_Mean_Absolute_Residual,continuity_RMS,continuity_Linfty" \
                "x_momentum_Mean_Absolute_Residual,x_momentum_RMS,x_momentum_Linfty" \
                "y_momentum_Mean_Absolute_Residual,y_momentum_RMS,y_momentum_Linfty" \
                "", comments=""
            )
    
    print(f"[checkpoint saved @ iteration {iter}]\n")