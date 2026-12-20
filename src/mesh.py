import gmsh
import numpy as np

from collections import defaultdict
from typing import NamedTuple

# Note:
# - defaultdict: specialized Python dicitionary that automatically creates default value when accessing a key that doesn't exist
# - NamedTuple: structured container for related data; way to group multiple variables into a single object

from .boundaries import BC_NAME_TO_ID
# VELOCITY_INLET  = 0
# PRESSURE_OUTLET = 1
# SLIP_WALL       = 2
# NO_SLIP_WALL    = 3

# BC_NAME_TO_ID = {
#     "velocity-inlet": VELOCITY_INLET,
#     "pressure-outlet": PRESSURE_OUTLET,
#     "slip-wall":      SLIP_WALL,
#     "no-slip-wall":   NO_SLIP_WALL,
# }

# ------------------------------------------------------------------ #
#                    Numba-Compatible Containers                     #
# ------------------------------------------------------------------ #

class MeshArrays(NamedTuple):
    """
    Store mesh details needed for computation as flat NumPy arrays.
    """

    # nodes / cells
    node_coords:    np.ndarray   # (n_nodes, 2)   
    cells:          np.ndarray   # (n_cells, 4) 
    cell_centroids: np.ndarray   # (n_cells, 2)  
    cell_areas:     np.ndarray   # (n_cells,)     
    n_cells:        int

    # internal faces
    internal_face_nodes:     np.ndarray  # (n_int, 2) 
    internal_face_cells:     np.ndarray  # (n_int, 2)    [P, N]
    internal_face_normals:   np.ndarray  # (n_int, 2)    P → N
    internal_face_lengths:   np.ndarray  # (n_int,)   
    internal_face_centroids: np.ndarray  # (n_int, 2) 
    n_internal:              int

    # boundary faces
    boundary_face_nodes:     np.ndarray  # (n_bnd, 2) 
    boundary_face_cells:     np.ndarray  # (n_bnd,)   
    boundary_face_types:     np.ndarray  # (n_bnd,)   
    boundary_face_normals:   np.ndarray  # (n_bnd, 2) 
    boundary_face_lengths:   np.ndarray  # (n_bnd,)   
    boundary_face_centroids: np.ndarray  # (n_bnd, 2) 
    n_boundary:              int

    # node → cells CSR
    node_cell_indptr:  np.ndarray       # (n_nodes + 1,) 
    node_cell_indices: np.ndarray       # (n_total,)     

    # cell → internal-face CSR
    cell_int_face_indptr:  np.ndarray   # (n_cells + 1,)  
    cell_int_face_indices: np.ndarray   # (n_entries,)      face id
    cell_int_face_sign:    np.ndarray   # (n_entries,)      +1 if owner, -1 if 

    # cell → boundary-face CSR
    cell_bnd_face_indptr:  np.ndarray   # (n_cells + 1,)  
    cell_bnd_face_indices: np.ndarray   # (n_entries,)    

    # matrices for weighted LSQ
    wlsq_G_inv:     np.ndarray          # (n_cells,    3)   symmetric G_c⁻¹ = [inv00, inv01, inv11] (Note: inv01=inv10 since symmetric)
    wlsq_wtw_d_int: np.ndarray          # (n_internal, 2)   W^T W d_PN   per internal face
    wlsq_wtw_d_bnd: np.ndarray          # (n_boundary, 2)   W^T W d_v    per boundary face

class CSRPattern(NamedTuple):
    """
    Fixed sparsity pattern shared by M_u, M_v and L matrices.
    """

    indptr:   np.ndarray  # (n_cells + 1,) 
    indices:  np.ndarray  # (nnz,)         
    diag_idx: np.ndarray  # (n_cells,)        position of M[i, i]
    PN_idx:   np.ndarray  # (n_int,)          position of M[P, N]
    NP_idx:   np.ndarray  # (n_int,)          position of M[N, P]


# ------------------------------------------------------------------ #
#                                Mesh                                #
# ------------------------------------------------------------------ #

class Mesh:
    """
    Reads a 2D structured quad mesh from Gmsh.
    """

    def __init__(self, filename):
        """
        - reads the mesh
        - builds the connectivity
        - computes geometric parameters (cell centroid, cell area, face center, face length, face normal)
        - builds CSR for node --> cell
        - builds CSR for cell --> face
        - builds CSR for M_u, M_v, and L matrices
        """

        self.filename = filename
        self._read_mesh()
        self._build_connectivity()
        self._compute_geom()
        self._precompute_wlsq()
        self._build_node_cell_csr()
        self._build_cell_face_csr()
        self._build_csr_pattern()


    # -------------------------------------------------------------- #
    #                         Load Mesh                              #
    # -------------------------------------------------------------- #

    def _read_mesh(self):
        """
        Read the mesh using Gmsh python API.
        """

        # initialize Gmsh + open mesh
        gmsh.initialize()
        gmsh.open(str(self.filename))

        # ---------- nodes ---------- #
        gmsh.model.mesh.removeDuplicateNodes() # remove duplicate nodes

        # Returned data from getNodes():
        # - tags:   unique identifiers assigned to each node by Gmsh
        # - coords: coordinates of each node (x, y, z) 
        # - _:      parametric coordinates associated with the nodes
        tags, coords, _ = gmsh.model.mesh.getNodes()

        # convert returned data into NumPy arrays
        tags   = np.asarray(tags, dtype=np.int64)
        coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)[:, :2] # convert 1D array from Gmsh to rows of 3 then take only the 'x' and 'y'

        # sort the tags + coords
        order  = np.argsort(tags)
        tags   = tags[order]
        coords = coords[order]

        # create dictionary to map Gmsh tags
        tag_to_idx = {int(t): i for i, t in enumerate(tags)} # dict: {gmsh tag: array index}

        # store number of nodes + coordinates of nodes
        self.n_nodes     = coords.shape[0] # number of rows
        self.node_coords = coords # (n_nodes, 2)

        # ---------- quad cells ---------- #

        # Returned data from getElements():
        # - etypes: element types present in the mesh (should only be one entry b/c only quad cells)
        # - _ :     element tags
        # - enodes: node tags associated with each element type (i.e. all the nodes associated with the etype as a single 1D array)
        #
        # Note:
        # - dim=2 --> means retrieve 2D elements
        # - 'enodes' are retuned in an ordered sequence (e.g. first 4 entries will correspond with the 1st cell, next 4 to the 2nd, ...)
        etypes, _, enodes = gmsh.model.mesh.getElements(dim=2)

        blocks = [] # list to hold element blocks

        for etype, nodes in zip(etypes, enodes):
            npe = gmsh.model.mesh.getElementProperties(etype)[3] # returns number of nodes per element
            
            if npe != 4:
                raise NotImplementedError(f"Only quad cells supported (got {npe}-node element)") # raise error if cells are not quads
            
            blocks.append(np.asarray(nodes, dtype=np.int64).reshape(-1, 4)) # reshape the array of nodes associated with the element type

        if not blocks:
            raise RuntimeError("Mesh contains no 2D cells")

        cells_tag = np.vstack(blocks) # vertically stack blocks where each block corresponds to an element type (we only have one element type: quads, so this is fruitless)
        cells_idx = np.empty_like(cells_tag, dtype=np.int32) # initialize empty NumpPy array for cell indices (same shape as 'cells_tag')

        # Loop through each node in cell_tag and convert to cell_idx        
        # - i = row which corresponds to a node of that cell
        # - j = column which corresponds to a node of that cell
        for i in range(cells_tag.shape[0]):
            for j in range(4): 
                cells_idx[i, j] = tag_to_idx[int(cells_tag[i, j])]

        # store number of cells + matrix of indices of nodes corresponding to cells
        self.n_cells = cells_idx.shape[0]
        self.cells   = cells_idx # (n_cells, 4)

        # ---------- boundary edges ---------- #
        self._boundary_edges = {} # empty Python dictionary to store edges associated w/ a boundary (dict: {boundary: associated nodes w/ boundary face})

        # Returned data from getPhysicalGroups():
        # - dim: dimension of the physical group
        # - tag: unique identifier of that physical group
        #
        # Note:
        # - "PhysicalGroups" are collections of named geometric entities
        # - dim=1 --> means retrieve only physical groups containing 1D entities (i.e. curves)
        for dim, tag in gmsh.model.getPhysicalGroups(dim=1):
            name   = gmsh.model.getPhysicalName(dim, tag) # return name of the physical group
            curves = gmsh.model.getEntitiesForPhysicalGroup(dim, tag) # return geometric entity tags (e.g. curve tags for 1D boundaries)

            blocks = [] # list to hold boundary type's nodes

            # Loop through each curve of the physical group      
            # - c = a curve of the group
            # - n = the nodes for the curves (i.e. nodes of the curve's endpoints)
            # 
            # Note:
            # - curve can be made of multiple edges (face) i.e. many nodes can make up a curve
            # - 2 nodes make up and edge (face) which is why we use "reshape(-1, 2)"
            for c in curves:
                _, _, lnodes = gmsh.model.mesh.getElements(dim=1, tag=c) # returns 'nodeTags' of the curve
                for n in lnodes:
                    blocks.append(np.asarray(n, dtype=np.int64).reshape(-1, 2)) # reshape returned 1D array of the 'nodeTags' of the curve so that each row will represent an edge
            if not blocks: 
                raise RuntimeWarning(f'No curves associated with "{name}" boundary')
                continue

            edges_tag = np.vstack(blocks) # vertically stack blocks where each block corresponds to nodes of a physical group (boundary)
            edges_idx = np.empty_like(edges_tag, dtype=np.int32) # initialize empty NumpPy array for edge indices (same shape as 'edges_tag')

            # Loop through each node in edges_tag and convert to edges_idx (by converting node tag to node idx) for the current boundary        
            # - i = row which corresponds to an edge of that boundary
            # - j = column which corresponds to a node of that edge (only 2 nodes associated w/ each edge)
            for i in range(edges_tag.shape[0]):
                for j in range(2):
                    edges_idx[i, j] = tag_to_idx[int(edges_tag[i, j])]

            # store node indices of the current boundary into dict
            self._boundary_edges[name] = edges_idx # (n_edges of current boundary, 2)

            # Example:
            # self._boundary_edges = {
            #     "inlet": np.array([
            #         [0, 1],
            #         [1, 2]
            #     ]),
            #     "outlet": np.array([
            #         [10, 11],
            #         [11, 12]
            #     ]),
            #     "airfoil": np.array([
            #         [20, 21],
            #         [21, 22]
            #     ])
            # }

        # close Gmsh (end of interaction w/ API)
        gmsh.finalize() 


    # -------------------------------------------------------------- #
    #                     Face Connectivity                          #
    # -------------------------------------------------------------- #
    
    # Overview:
    # - moving from cell connectvity and boundary connectivity to face connectivity
    # - determine which faces are internal faces and which are boundary faces
    # - determine the two cells associated with each internal face
    # - determine the boundary condition associated with each boundary face

    def _build_connectivity(self):

        # edge_to_cells: dictionary with key of nodes of an edge and value of the cells that share that edge
        # - key: (a, b) where 'a' and 'b' are the nodes of the edge of the cell
        # - value: list of the cell indices that share that edge
        #
        # Example:
        # edge_to_cells = {
        #     (0, 1): [0, 3],
        #     (1, 2): [0, 1],
        #     (2, 3): [0],
        # }
        # - edge (0, 1) is shared by cells 0 and 3
        #
        # Note:
        # - we are appending the index of the cell that has to the key of the edge (mapping edge to cell that has it)
        # - sorting is necessary so that the key for the edge is not dependent on order (e.g. edge (a,b) must be same as edge (b, a))
        # - defaultDict automatically create default value when accessing a key that doesn't exist
        edge_to_cells = defaultdict(list) 

        # Loop through each node for each cell (but actually in the second loop its more like edges of the cell)   
        # - cell_idx = a cell of the group
        # - counter = a counter to go through nodes of the quad cell (goes from 1-4 to loop throuhg the nodes)
        for cell_idx in range(self.n_cells):
            cell = self.cells[cell_idx] # recall self.cells (n_cells, 4) where the 4 corresponds to the nodes that make up the quad cell
            
            for counter in range(4):
                a, b = int(cell[counter]), int(cell[(counter + 1) % 4]) # (a, b) is the two nodes that make up an edge of the cell
                edge_to_cells[(a, b) if a < b else (b, a)].append(cell_idx) # append the cell_idx value to the edge key


        # edge_to_bc: dictionary with key of nodes of an edge and value of the boundary type denoted by an index
        # - key: (a, b) where 'a' and 'b' are the nodes of the edge of the cell
        # - value: list of the cell indices that share that edge
        #
        # edge_to_bc = {
        #     (0, 1): 1,  # inlet
        #     (1, 2): 1,  # inlet
        #     (10, 11): 2, # outlet
        #     (20, 21): 3  # airfoil wall
        # }
        edge_to_bc = {}

        # Loop through the the nodes of each edge of each boundary condition
        # - name = the name of the boundary item (1 item for each boundary i.e. # of boundary edge items = # of unique boundaries)
        # - edges = the edges associated with the boundary 
        # - a, b = the nodes associated with the edge of a boundary
        # 
        # Note:
        # - it is necessary to sort the edge so that the key is consistent (so that edge (a, b) is the same as edge (b, a))
        for name, edges in self._boundary_edges.items():
            bc_id = BC_NAME_TO_ID[name] # get the integer corresponding to the boundary by using the 'name' as the BC key
            for a, b in edges:
                edge_to_bc[(int(a), int(b)) if a < b else (int(b), int(a))] = bc_id

        # Note:
        # - int_n: node indices defining internal faces (n_internal, 2)
        # - int_c: the two cell indices touching the internal face (n_internal, 2)
        # - bnd_n: node indices defining the boundary face (n_boundary, 2)
        # - bnc_c: cell index of cell touching the boundary face (n_boundary, )
        int_n, int_c = [], []
        bnd_n, bnd_c, bnd_t = [], [], []

        # Recall:
        # - edge_to_cells has a key of the nodes for every edge and value of the cells that have (i.e. touching) that edge 
        #
        # Loop through EVERY single edge going through the nodes making up the edge (a,b)
        # - (a, b) = index of nodes that make up th edge
        # - cs = cells that have (i.e. touching) that edge
        for (a, b), cs in edge_to_cells.items():

            # if len(cs) == 2 --> then it is a internal face (edge)
            if len(cs) == 2:
                int_n.append((a, b))             # append the nodes of the edge to nodes defining an internal face
                int_c.append((min(cs), max(cs))) # append the cells touching that edge 

                # Note: the cells are appended in a sorted order based on cell index smaller then larger

            # if len(cs) == 1 --> then it is a boundary face (edge)
            elif len(cs) == 1:
                bc = edge_to_bc.get((a, b)) # returns the boundary type (denoted by an integer) for the (a, b) edge

                if bc is None:
                    raise RuntimeError(f"Edge ({a},{b}) missing BC assignment") # means the boundary face has no BC assigned to it
                
                bnd_n.append((a, b)) # append the nodes of the edge to nodes defining a boundary face
                bnd_c.append(cs[0]) # append the cell (singular, not plural) touching that edge
                bnd_t.append(bc) # append the integer associated with what type of BC it is for the current boundary face
            
            else:
                raise RuntimeError(f"Non-manifold edge ({a},{b}): {len(cs)} cells")

        # assign properties for the internal values
        self.internal_face_nodes = np.asarray(int_n, dtype=np.int32) # (n_internal, 2)
        self.internal_face_cells = np.asarray(int_c, dtype=np.int32) # (n_internal, 2)
        self.n_internal          = self.internal_face_nodes.shape[0] # (n_internal)

        # assign properties for the boundary values
        self.boundary_face_nodes = np.asarray(bnd_n, dtype=np.int32) # (n_boundary, 2)
        self.boundary_face_cells = np.asarray(bnd_c, dtype=np.int32) # (n_boundary,)
        self.boundary_face_types = np.asarray(bnd_t, dtype=np.int32) # (n_boundary,)
        self.n_boundary          = self.boundary_face_nodes.shape[0] # (n_boundary)


    # -------------------------------------------------------------- #
    #                     Geometric Quantities                       #
    # -------------------------------------------------------------- #

    # Overview:
    # - compute geometric properties of every cell and face in the 2D mesh
    # - cells: centroid, area
    # - faces: centroid, length, and unit normal vectors

    def _compute_geom(self):
        coords = self.node_coords # get all the node coords (Recall: node_coords = (n_nodes, 2))

        # ---- cells ---- #
        pts = coords[self.cells] # get the four node indices belonging to each quad cell (Recall: cells = (n_cells, 4) the nodes making up a cell so combining them gives (n_cells, 4, 2))
        self.cell_centroids = pts.mean(axis=1) # average over nodes within each cell (gives a (n_cells, 2))

        # pts = np.array([
        #     [                       # cell 0
        #         [0.0, 0.0],         # node 0
        #         [1.0, 0.0],         # node 1
        #         [1.0, 1.0],         # node 4
        #         [0.0, 1.0]          # node 3
        #     ],
        #     [                       # cell 1
        #         [1.0, 0.0],         # node 1
        #         [2.0, 0.0],         # node 2
        #         [2.0, 1.0],         # node 5
        #         [1.0, 1.0]          # node 4
        #     ]
        # ])
        #
        # - pts.shape = (n_cells, 4, 2)
        # - dimension 0 --> cell number
        # - dimension 1 --> node number within that cell
        # - dimension 2 --> coordinate component (x, y)

        # find area of a polygon using the shoelace formula (do I know its derivation? no ... )
        x, y = pts[..., 0], pts[..., 1] # separate all the x- and y-coordinates

        # for instance 'x' (and similarly 'y') may look like: 
        # x = np.array([
        #     [0, 1, 1, 0],  # cell 0
        #     [1, 2, 2, 1],  # cell 1
        #     [2, 3, 3, 2]   # cell 2
        # ])
        # so doing x[:,0] would select every row and the '0' index from each to get --> x[:,0] = [0, 1, 2]
        self.cell_areas = 0.5 * np.abs(
              x[:,0]*y[:,1] - x[:,1]*y[:,0]
            + x[:,1]*y[:,2] - x[:,2]*y[:,1]
            + x[:,2]*y[:,3] - x[:,3]*y[:,2]
            + x[:,3]*y[:,0] - x[:,0]*y[:,3]
        )

        # ---- faces ---- #
        def face_geom(face_nodes, owner_cells):
            # - face_nodes: the node indices defining each face (a, b) (n_faces, 2)
            # - owner_cells: the cell that owns the face (i.e. cell P) (n_faces, )
            
            p1 = coords[face_nodes[:, 0]] # face_nodes[:, 0] gives gives node index of one end of the edge then coords gives the (x, y) associated with that node
            p2 = coords[face_nodes[:, 1]] # face_nodes[:, 1] gives gives node index of the other end of the edge then coords gives the (x, y) associated with that node
            # - p1 and p2 have shape (n_faces, 2)
            # - p1 and p2 are coordinates of the ends of an face (p1 is one end, p2 is the other)
            # - p1 = [
            #     [x0, y0],
            #     [x1, y1],
            #     [x2, y2]
            #   ]
            
            vec = p2 - p1 # vector pointing from one end of the edge (p1) to the other end (p2) to make up the face
            length = np.linalg.norm(vec, axis=1) # magnitude of the vector 
            # Note: 
            # - axis=1 means operate across the column, axis=0 means operate down the row)
            # - axis tells NumPy which dimension to collapse so in (n_faces, 2) we want to collapse the '2' hence axis=1

            # Recall: normal of v1 with (x1, y1) is v_norm (-y1/length, x1/length)
            nx = -vec[:, 1] / length 
            ny = vec[:, 0] / length
            
            cent = 0.5 * (p1 + p2) # center of the face(s)
            d = cent - self.cell_centroids[owner_cells] # distance from the face center to cell centroid

            # determine if normal points towards or away from cell center
            flip = (d[:, 0]*nx + d[:, 1]*ny) < 0.0 # if positive we get 0 b/c it points away from cell center (so no flip needed, the <0.0 returns 0); if negative we get 1 b/c it points toward the cell center (so flip needed, the <0.0 returns 1)
            nx[flip] *= -1.0
            ny[flip] *= -1.0
            
            # Return:
            # - np.column_stack([nx, ny]): x- and y- normal directions
            # - length: length of the edge (face)
            # - cent: center of the edge (face)
            return np.column_stack([nx, ny]), length, cent

        # run the function to define the face geometry for internal faces
        n, l, c = face_geom(self.internal_face_nodes, self.internal_face_cells[:, 0]) # note that the "owner" (cell P) is 
        self.internal_face_normals   = n
        self.internal_face_lengths   = l
        self.internal_face_centroids = c

        # IMPORTANT: Note that the owner cell (cell P) for internal faces is the first index (0).
        #            Therefore, normals will be defined from index 0 -> 1 i.e. cell P is 0 and cell N is 1.
        #            Could easily have been [:, 1] but doesn't matter... just stay consistent!
        #            P: index 0; N: index 1
        #            TLDR; the normal that we store is always going to point from cell P -> N

        # run the function to define the face geometry for the boundary faces
        n, l, c = face_geom(self.boundary_face_nodes, self.boundary_face_cells)
        self.boundary_face_normals   = n
        self.boundary_face_lengths   = l
        self.boundary_face_centroids = c


    # -------------------------------------------------------------- #
    #                    Node → Cells CSR                            #
    # -------------------------------------------------------------- #
    
    # Overview:
    # - function that builds a node -> cell connectivity map using CSR (Compressed Sparse Row) storage
    # - answers the question of "given a node, which cells share that node?" i.e. nodes touching the cell
    # - useful for node-based gradient (as we need to know cells that have the node)
    
    def _build_node_cell_csr(self):

        # counts: counts how many cells share a node (n_node,) where each entry is an integer of how many cells have that node
        counts = np.zeros(self.n_nodes, dtype=np.int32) 

        # Loop through each cell and the nodes that make up the cell
        # - ci = index of the cell
        # - cn = nodes making up the cell (4 per 'ci' i.e. cell)
        for ci in range(self.n_cells):
            for cn in self.cells[ci]:
                counts[cn] += 1 

        # we know how many cells each node belongs to, but haven't stored which cells they are

        # Recall: 'indptr' stores the start and end position for the 'data' and 'indices' of each row
        # Note: 'indptr' here stores the starting and ending positions for each node's cell list
        indptr = np.zeros(self.n_nodes + 1, dtype=np.int32)
        np.cumsum(counts, out=indptr[1:])

        # Example: for what the cumsum does
        # - imagine we have -> counts = [1, 2, 1, 1, 2, 1]
        # - the cumsum produces -> [1, 3, 4, 5, 7, 8]
        # - code storest the results starting at indptr[1] so that we get -> indptr = [0, 1, 3, 4, 5, 7, 8]
        # - we can interpret it as:
        #   - node 0 -> starts at 0 ends at 1 (exclusive, so actually 1 - the node only has 1 cell that uses it)
        #   - node 1 -> starts at 1 ends at 3 (exclusive, so actually 2)
        #   - node 2 -> starts at 3 ends at 4 (exclusive, so actually 3 - the node only has 1 cell that uses it)

        # Note:
        # -indptr[-1] gives us the last entry which is also the total number of non-zero entries (i.e. node-to-cell connections)
        # -'indices' cointains the actual connected cell numbers its the "data" so to say
        indices = np.empty(indptr[-1], dtype=np.int32)

        # Example: for node 4
        # - indptr = [0, 1, 3, 4, 5, 7, 8]
        # - indices[indptr[v]:indptr[v+1]]
        # - indices[indptr[4]:indptr[5]]
        # - indices[5:7]
        # - result -> [0, 1] i.e. node 4 is connected to cells 0 and 1
        
        # cursor: holds the starting positions for each node
        cursor  = indptr[:-1].copy() # 1 less because last entry in indptr is for end of final node storage

        # Note:
        # - v: which node we are currently processing
        # - ci: which cell we are currently processing
        # - cursor[v]: where to write the current cell index in the CSR storage array
        # - indices[cursor[v]] = ci: record that cell 'ci' is connected to node 'v'

        # Loop through each cell and the nodes that make up the cell
        # - ci = index of the cell
        # - v = nodes making up the cell (4 per 'ci' i.e. cell)
        for ci in range(self.n_cells):
            for v in self.cells[ci]:
                indices[cursor[v]] = ci # add the index of the cell to one of the indices correspoding to that node (currently at index 'v')
                cursor[v] += 1 # update the index to populate for that node (since we just filled current position)

        self.node_cell_indptr  = indptr
        self.node_cell_indices = indices

        # - indptr: stores the start and end points for a node in order to parse 'indices' (e.g. for node 4, the corresponding 'indices' are indptr[4:5])
        # - indices: basically data in that it stores a row of which cells correspond to that node and the cutoffs between the nodes comes from 'indptr'

    # -------------------------------------------------------------- #
    #                    Cells → Face CSR                            #
    # -------------------------------------------------------------- #

    # Overview:
    # - building face connectivity
    # - want to answer: 
    #   - which internal faces belong to cell 'x'?
    #   - which boundary faces belong to cell 'y'? ('x' and 'y' are just random int indices)
    #
    # - currently we have:
    # self.internal_face_cells = np.array([
    #     [0, 1],  # Internal face 0: cell_P=0, cell_N=1 (i.e. internal face 0 is between cell_P=0 and cell_N=1)
    #     [1, 2],  # Internal face 1: cell_P=1, cell_N=2
    #     [2, 3]   # Internal face 2: cell_P=2, cell_N=3
    # ])
    # self.boundary_face_cells = np.array([
    #     0, 0, 1, 2, 3, 3 # these correspond to the cells associated w/ that boundary face
    # ])
    #
    # - notice the key difference that each internal face belongs to 2 cells (P and N) and each boundary face belongs to only 1 cell
    # - the goal is to build CSR structures for cell -> internal faces, cell -> boundary faces

    def _build_cell_face_csr(self):

        n = self.n_cells # total number of cell

        int_counts = np.zeros(n, dtype=np.int32) # number of internal faces associated with each cell
        bnd_counts = np.zeros(n, dtype=np.int32) # number of boundary faces associated with each cell

        # Loop through internal faces and add to the count for cell_P and cell_N touching that face
        for i in range(self.n_internal):
            int_counts[self.internal_face_cells[i, 0]] += 1
            int_counts[self.internal_face_cells[i, 1]] += 1

        # Loop through boundary faces and add to the count for the boundary cell touching that face
        for i in range(self.n_boundary):
            bnd_counts[self.boundary_face_cells[i]] += 1

        # same cumulative-operation as before...
        # int_indptr: gives the indices denoting the starting (and end) locations for an internal cell for the CSR
        # Example:
        # int_counts = [1, 2, 2, 1]
        # int_indptr = [0, 1, 3, 5, 6]
        # - tells us that the list of internal faces for cell 1 is between 1:3 in the 'int_indices' (defined below)
        int_indptr = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(int_counts, out=int_indptr[1:]) # fills int_indptr[1:] with the cumulative sum of int_counts

        # bnd_indptr: gives the indices denoting the starting (and end) locations for a boundary cell for the CSR
        # naturally we expect bnd_indptr to be shorter b/c less boundary cells so less non-zero entries
        # Example:
        # bnd_counts = [2, 1, 1, 2]
        # bnd_indptr = [0, 2, 3, 4, 6]
        # - tells us that the list of boundary faces for cell 2 is between 3:4 in the 'int_indices' (defined below)
        bnd_indptr = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(bnd_counts, out=bnd_indptr[1:]) # fills bnd_indptr[1:] with the cumulative sum of bnd_counts


        # 'indices' will actually store the index of the faces associated with the cell (the 'indptr' serves as like the fences in the data)
        # Example:
        # int_counts = [1, 2, 2, 1]
        # int_indptr = [0, 1, 3, 5, 6]
        # bnd_counts = [2, 1, 1, 2]
        # bnd_indptr = [0, 2, 3, 4, 6]
        # 
        # for cell 1:
        # - internal faces are between int_indices[1:3]
        # - boundary faces are between int_indices[2:3]
        #
        # int_signs: stores the signs (for face normal) associated with each internal face for each cell
        int_indices = np.empty(int_indptr[-1], dtype=np.int32)
        int_signs   = np.empty(int_indptr[-1], dtype=np.int8)
        bnd_indices = np.empty(bnd_indptr[-1], dtype=np.int32)

        # ci: cursor for the internal face int_indptr (i.e. where to put the entry in (temporary counter for each cell))
        ci = int_indptr[:-1].copy()

        # Loop through all internal faces; for each internal face add the face index to the "storing" for the current internal cell
        for i in range(self.n_internal):
            P = self.internal_face_cells[i, 0] # cell P associated with the internal face
            N = self.internal_face_cells[i, 1] # cell N associated with the internal face

            # ci[P] is the cursor for the current (P) cell
            int_indices[ci[P]] = i; # add the internal face index to one of the "positions" for that cell     
            int_signs[ci[P]] =  1;  
            ci[P] += 1

            # ci[N] is the cursor for the neighbor (N) cell
            int_indices[ci[N]] = i;  
            int_signs[ci[N]] = -1;  
            ci[N] += 1

        # IMPORTANT: 
        # - the 'int_signs' accounts for the orientation (direction) of the face normal relative to the cell currently being processed
        # - i.e. the normal for the neighbor cell should actually be [-1 * {face normal that was stored}] since the face normals are all P -> N
        # - there is only one normal per face, the sign accounts for having 'P' and 'N'

        # cb: cursor for the boundary face bnd_indptr (i.e. where to put the entry in (temporary counter for each cell))
        cb = bnd_indptr[:-1].copy()

        # Loop through all boundary faces; for each boundary face add the face index to the "storing" for the current boundary cell
        for i in range(self.n_boundary):
            c = self.boundary_face_cells[i] # cell associated with the boundary face

            # cb[c] is the cursor for that cell
            bnd_indices[cb[c]] = i; # add the boundary face index to one of the "positions" for that cell    
            cb[c] += 1

        # Note: 
        # - each internal face is recorded twice (once as P and once as N with opposite signs)
        # - each boundary face is recorded once

        # add the CSR for the [internal cells --> internal face]
        self.cell_int_face_indptr  = int_indptr
        self.cell_int_face_indices = int_indices
        self.cell_int_face_sign    = int_signs

        # add the CSR for the [boundary cells --> boundary face]
        self.cell_bnd_face_indptr  = bnd_indptr
        self.cell_bnd_face_indices = bnd_indices

        # so should be able to index a cell and get the according faces for internal or boundary...


    # -------------------------------------------------------------- #
    #              CSR pattern for M_u, M_v, L                       #
    # -------------------------------------------------------------- #
    
    # Overview:
    # - function which builds the location of al potentially nonzero matrix coefficients
    # - these potentially nonzero entities are those of the neighbors (off-diagonals) of the current cell (diagonals)
    def _build_csr_pattern(self):

        n = self.n_cells # number of cells
        
        neighbours = [set() for _ in range(n)] # creates a list containing one empty set for each cell (sets are for unique items i.e. no duplicates)

        # Loop through each internal face (self.n_internal is # of internal faces)
        for i in range(self.n_internal):

            P = int(self.internal_face_cells[i, 0]) # owner cell (cell P) associated with the face
            N = int(self.internal_face_cells[i, 1]) # neighbor cell (cell N) associated with the face (cell that shares the face)
            
            neighbours[P].add(N) # add the neighbors of P i.e. N to the set for P
            neighbours[N].add(P) # add the neighbors of N i.e. P to the set for N

            # neighbours = [
            #     {1, 2},  # Cell 0 is neighbors with cell 1 and 2
            #     {0, 3},  # Cell 1 is neighbors with cell 0 and 3
            #     {0, 3},  # Cell 2
            #     {1, 2}   # Cell 3
            # ]

        # 'indptr' used to determine how many matrix entries each row needs (the fences between cells)
        indptr  = np.zeros(n + 1, dtype=np.int32)

        # below is an ad-hoc cumulative sum where we have for each cell:
        # - one diagonal entry for itself (which is the +1)
        # - one off-diagonal entry for each neighbor (which is the len(neighbours[i]))
        for i in range(n):
            indptr[i + 1] = indptr[i] + 1 + len(neighbours[i])

        # nnz: number of nonzero entries; in our case, number of structurally allocated entries (might be zero later but accounts for all diag + neighbors for now)
        nnz = int(indptr[-1]) # last index will give total number of entries; its the end of the cumulative sum (total number of diagonal and off-diagonal cells)

        # allocate the CSR arrays
        indices  = np.empty(nnz, dtype=np.int32) # stores index associated with each matrix coefficient as a flat array
        
        row_pos  = {i: {} for i in range(n)} 
        # - dictionary of dictionaries that serves as a lookup table
        # - outer key is the row position (i) in the M_{i,j} matrix
        # - inner key is the column position (j) in the M_{i,j} matrix
        # - value is the position in the flattened array
        #
        # row_pos = {
        #     0: {0: 0, 1: 1, 2: 2},
        #     1: {1: 3, 0: 4, 3: 5},
        #     2: {2: 6, 0: 7, 3: 8},
        #     3: {3: 9, 1: 10, 2: 11}
        # }
        
        diag_idx = np.empty(n, dtype=np.int32)
        # - stores the position of each cell's diagonal coefficient in the flattened CSR storage
        # - for instance, diag_idx[2] = location of M_{2,2}

        # Loop through each cell 
        # - i = index of the cell (as 'n' is number of cells)
        # - j = neighbors of that cell

        # Note: 
        # - 'p' is the position in the flattened CSR array (global position counter)
        #
        # IMPORTANT: 
        # eventually there will be an array of data corresponding to the flattened CSR array

        p = 0 # 'p' is the position in the flattened CSR array (global position counter)
        for i in range(n):
            
            # first things done is store the diagonal entry (if we are processing cell 0, we get p=0, i=0 -> populating M_{0,0})
            
            indices[p] = i # add the diagonal cell index at position 'p' on the flat array (the longer one with the diagonals + neighbors)
            
            diag_idx[i] = p # record the flat array position (p) of the diagonal coefficient of the current cell (i) 
            
            row_pos[i][i] = p # the matrix entry for row 'i' (cell i), column 'i' is stored at flat array position 'p'
            
            p += 1 # update the counter
            
            for j in sorted(neighbours[i]):

                indices[p] = j # add the off-diagonal cell index at position 'p' on the flat array (the longer one with the diagonals + neighbors)
                
                row_pos[i][j] = p # the matrix entry for row 'i' (cell i), column 'j' is stored as flat array position 'p'
                
                p += 1 # update the counter

        # IMPORTANT:
        # Notice that first entry for each cell in the flattened array is the diagonal position that is allocated for that cell.
        # For instance -> indices = [cell 0 | cell 1 | 2, 9, 1 | cell 3 | ...] where the first entry for "cell 2" is '2' since that is the diagonal (same for the other cells whcih should start w/ the diagonal cell idx itself) 

        # Example:
        # consider that we are constructing matrix row 1 with neighbors {0, 3}
        # 
        # - store diagonals:
        # indices[3] = 1
        # diag_idx[1] = 3
        # row_pos[1][1] = 3
        # 
        # - store neighbors:
        # indices[4] = 0
        # row_pos[1][0] = 4
        #
        # indices[5] = 3
        # row_pos[1][3] = 5

        # here we are using the row_pos dictionary that was built to create direct pointer to the two matrix coeffs associated w/ each internal face
        # - PN_idx: 
        # - NP_idx:
        PN_idx = np.empty(self.n_internal, dtype=np.int32)
        NP_idx = np.empty(self.n_internal, dtype=np.int32)

        # Loop through each internal face and for each internal face, record 
        for i in range(self.n_internal):

            # Note:
            # - goal is to get the P-N and N-P coeffs for an internal face
            # - PN_idx[i]: holds the location of M_{PN} for face 'i'
            # - NP_idx[i]: holds the location of M_{NP} for face 'i'
            # - so if we are processing face 'i' we know which M_{P,N} and M_{N,P} (i.e. the coefficients) we are working with 

            P = int(self.internal_face_cells[i, 0]) # first cell index in 'internal_face_cells'
            N = int(self.internal_face_cells[i, 1]) # second cell index in 'internal_face_cells'

            PN_idx[i] = row_pos[P][N] # 'row_pos[P][N]' gives the position in the flattened array for M_{P,N}
            NP_idx[i] = row_pos[N][P] # 'row_pos[N][P]' gives the position in the flattened array for M_{N,P}

        # create a an instance of the CSRPattern class (user-defined) that will be used later for M_u, M_v, and L CSR construction
        self.csr_pattern = CSRPattern(
            indptr   = indptr,
            indices  = indices,
            diag_idx = diag_idx,
            PN_idx   = PN_idx,
            NP_idx   = NP_idx,
        )

    def _precompute_wlsq(self):
        """
        Precompute weighted least-squares (WLSQ) gradient coefficients.
        * wlsq_G_inv       : (n_cells,   3)  ->  symmetric 2x2 inverse per cell
        * wlsq_wtw_d_int   : (n_internal, 2) ->  W^T W d  (internal)
        * wlsq_wtw_d_bnd   : (n_boundary, 2) ->  W^T W d  (boundary)

        """

        # Recall that the WLSQ equation is as below: 
        #
        #   ∇φₚ = G⁻¹dᵀWᵀW (φₙ - φₚ)
        #
        # where G = dᵀWᵀWd
        #
        # Note: 
        # - (φₙ - φₚ)  --> shape of (n_faces,) as we consider the difference across each face
        # - ∇φₚ       --> shape of (n_cells,) as the result is the gradient of each cell P
        # - G and G⁻¹ --> shape of (n_cells, n_faces) (which I honestly got more by deduction b/c this is not an intuitive physical coefficient)

        # For the precomputation, we are going to build:
        # - G = dᵀWᵀWd for each cell
        # - WᵀWd for each internal face
        # - WᵀWd for each boundary face

        # Where the 'G' comes from is self-explanatory, but for the WᵀWd let's dive a little deeper
        #
        # It comes from the dᵀWᵀW we multiply G⁻¹ by... consider the expansion of WᵀWd
        # 
        # For each cell we get something like, 
        #
        # dᵀWᵀW  = [d_{x,1} w_1^2 Δφ_1   d_{x,2} w_2^2 Δφ_2   d_{x,3} w_3^2 Δφ_3
        #           d_{y,1} w_1^2 Δφ_1   d_{y,2} w_2^2 Δφ_2   d_{y,3} w_3^2 Δφ_3] 
        # where
        # - the 1, 2, and 3 subscripts denotes the faces of the cell  

        # To process the contirbutions to G from a single internal face... we have
        # - the weight w^2 = 1 / (dx^2 + dy^2)
        # - contribution to G_P,face = w^2 [dx; dy] [dx, dy] (first [] is a column, second [] is a row)
        # - therefore, G_P,face = w^2 [dx^2 , dxdy ; dxdy , dy^2]
        # - so we get three contributions from each face:
        #   G_xx = w^2 dx^2
        #   G_xy = G_yx = w^2 dx dy
        #   G_yy = w^2 dy^2
        #
        # - the contribution of this internal face to the neighbor cell is the same because we get
        # - dx_N = -dx_P and dy_N = -dx_P
        # - 'w' stays the same because that is distance magnitude
        # - G_N,face = w^2 [(-dx)^2 , (-dx)(-dy) ; (-dx)(-dy) , (-dy)^2] = G_P,face
        # 
        # (stop thinking about this physically (though there is some physical idea), follow the math)

        n = self.n_cells # number of cells in the mesh

        G          = np.zeros((n, 3))               # G = dᵀWᵀWd for each cell --> symmetric 2x2: [G00, G01, G11]
        wtw_d_int  = np.empty((self.n_internal, 2)) # WᵀWd prefactor for each internal face
        wtw_d_bnd  = np.empty((self.n_boundary, 2)) # WᵀWd prefactor for each boundary face

        # ---------- internal faces ---------- #

        # Loop through each internal face and compute 'G' and 'WᵀWd'
        for i in range(self.n_internal):

            P = int(self.internal_face_cells[i, 0])     # owner cell P associated with the current internal face
            N = int(self.internal_face_cells[i, 1])     # neighbor cell N associated with the current internal face

            dx = self.cell_centroids[N, 0] - self.cell_centroids[P, 0]  # x-distance from cell P to cell N
            dy = self.cell_centroids[N, 1] - self.cell_centroids[P, 1]  # y-distance from cell P to cell N

            # Note: 
            # w_f   = 1/|d_f|
            # W^T W = diag(w_f^2) = 1/|d_f^2|
            # d_f   = sqrt(dx^2 + dy^2)
            # W^T W = 1/(dx^2 + dy^2)
            
            w2 = 1.0 / (dx*dx + dy*dy)  # = W^T W = 1/(dx^2 + dy^2) 

            # wtw_d_int = W^T W d_f  for an internal face
            wtw_dx = w2 * dx
            wtw_dy = w2 * dy

            wtw_d_int[i, 0] = wtw_dx
            wtw_d_int[i, 1] = wtw_dy

            # G_current_cell += (W^T W d_f) d_f^T (Note: same contribution to P and N)
            G[P, 0] += wtw_dx * dx # G00 for cell P
            G[P, 1] += wtw_dx * dy # G01 = G10 (symmetric) for cell P
            G[P, 2] += wtw_dy * dy # G11 for cell P

            G[N, 0] += wtw_dx * dx # G00 for cell N
            G[N, 1] += wtw_dx * dy # G01 = G10 (symmetric) for cell N
            G[N, 2] += wtw_dy * dy # G11 for cell N


        # ---------- boundary faces ---------- #

        # Loop through each boundary face (same idea as with internal face, except there is no neighbor cell)
        for i in range(self.n_boundary):

            c  = int(self.boundary_face_cells[i])
            dx = self.boundary_face_centroids[i, 0] - self.cell_centroids[c, 0]
            dy = self.boundary_face_centroids[i, 1] - self.cell_centroids[c, 1]

            w2 = 1.0 / (dx * dx + dy * dy)
            wtw_dx = w2 * dx
            wtw_dy = w2 * dy

            wtw_d_bnd[i, 0] = wtw_dx
            wtw_d_bnd[i, 1] = wtw_dy

            G[c, 0] += wtw_dx * dx
            G[c, 1] += wtw_dx * dy
            G[c, 2] += wtw_dy * dy


        # ---------- G_c^-1  for each cell (2x2 symmetric) ---------- #
        G_inv = np.empty((n, 3))
        for c in range(n):

            # compute the inverse for each 2x2 pretty manutally
            a = G[c, 0]     # G00
            b = G[c, 1]     # G01 = G10
            d = G[c, 2]     # G11
            
            det = a * d - b * b # determinant

            if det < 1e-30: det = 1e-30 # prevent divide by zero

            G_inv[c, 0] =  d / det  # G_inv00
            G_inv[c, 1] = -b / det  # G_inv01 = G_inv10
            G_inv[c, 2] =  a / det  # G_inv11

        # store results for the WLSQ matrices
        self.wlsq_G_inv     = G_inv
        self.wlsq_wtw_d_int = wtw_d_int
        self.wlsq_wtw_d_bnd = wtw_d_bnd


    # -------------------------------------------------------------- #
    #                    Numba Hand-Off                              #
    # -------------------------------------------------------------- #

    # Overview
    # - function to return an object that is an instance of the "MeshArrays" class
    # - this the object that will represent the mesh and is Numba compatible
    def to_arrays(self) -> MeshArrays:
        return MeshArrays(
            node_coords              = self.node_coords,
            cells                    = self.cells,
            cell_centroids           = self.cell_centroids,
            cell_areas               = self.cell_areas,
            n_cells                  = self.n_cells,
            internal_face_nodes      = self.internal_face_nodes,
            internal_face_cells      = self.internal_face_cells,
            internal_face_normals    = self.internal_face_normals,
            internal_face_lengths    = self.internal_face_lengths,
            internal_face_centroids  = self.internal_face_centroids,
            n_internal               = self.n_internal,
            boundary_face_nodes      = self.boundary_face_nodes,
            boundary_face_cells      = self.boundary_face_cells,
            boundary_face_types      = self.boundary_face_types,
            boundary_face_normals    = self.boundary_face_normals,
            boundary_face_lengths    = self.boundary_face_lengths,
            boundary_face_centroids  = self.boundary_face_centroids,
            cell_int_face_indptr     = self.cell_int_face_indptr,
            cell_int_face_indices    = self.cell_int_face_indices,
            cell_int_face_sign       = self.cell_int_face_sign,
            cell_bnd_face_indptr     = self.cell_bnd_face_indptr,
            cell_bnd_face_indices    = self.cell_bnd_face_indices,
            n_boundary               = self.n_boundary,
            node_cell_indptr         = self.node_cell_indptr,
            node_cell_indices        = self.node_cell_indices,
            wlsq_G_inv               = self.wlsq_G_inv,
            wlsq_wtw_d_int           = self.wlsq_wtw_d_int,
            wlsq_wtw_d_bnd           = self.wlsq_wtw_d_bnd,
        )

    # This is a Python convenience function that controls the representation of an object when you inspect it in Python.
    # So, when you inspect/print it, you will see something like [Mesh('naca4412.msh': 14816 cells, 21840 int faces, 192 bnd faces)] instead of a bunch of random numbers and characters for the object   
    def __repr__(self):
        return (f"Mesh({self.filename!r}: {self.n_cells} cells, "
                f"{self.n_internal} int faces, {self.n_boundary} bnd faces)")

    # Another convenience function but this one defines what len(object) returns
    def __len__(self):
        return self.n_cells 