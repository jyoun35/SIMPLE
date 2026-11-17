import gmsh # python API for Gmsh (https://gmsh.info/doc/texinfo/gmsh.html#Python-API)
import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree # for efficient spatial searching
from collections import defaultdict # automatically initialized dict
from src.helpers import plot_mesh

class Mesh:
    """
    - Reads a 2D mesh of structured quad cells from a Gmsh .msh file
    - Builds face connectivity and computes geometric quantities
    """

    def __init__(self, filename, plot=False):
        self.filename = filename
        self._read_mesh()                
        self._convert_indices()
        self._build_connectivity() 
        self._compute_geom_params()
        self._determine_node_cells()
        self._compute_wall_distance()
        if plot: plot_mesh(self)

    def _read_mesh(self):
        """
        Reads nodes and quads from mesh using the Gmsh API
        """

        # initialize Gmsh API to process mesh
        gmsh.initialize()
        gmsh.open(str(self.filename))

        # extract nodes of the mesh
        gmsh.model.mesh.removeDuplicateNodes()
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()

        self.node_tags = np.array(node_tags, dtype=int)
        self.node_coords = np.array(node_coords).reshape(-1, 3)[:, :2]
        self.tag_to_idx = {tag: i for i, tag in enumerate(self.node_tags)}

        # extract quad elements of the mesh
        element_types, element_tags, element_nodes = gmsh.model.mesh.getElements(dim=2)

        self.cells = []
        for type, nodes in zip(element_types, element_nodes):
            quads = np.array(nodes, dtype=int).reshape(-1, 4)
            self.cells.extend(quads.tolist())

        self.n_cells = len(self.cells)

        # extract boundary edges
        boundaries = gmsh.model.getPhysicalGroups(dim=1)

        self.boundary_edges = {} 
        for dimension, tag in boundaries:
            boundary_name = gmsh.model.getPhysicalName(dimension, tag)
            boundary_curves = gmsh.model.getEntitiesForPhysicalGroup(dimension, tag)

            boundary_edges = []
            for curve in boundary_curves:
                element_types, element_tags, element_nodes = gmsh.model.mesh.getElements(1, curve)

                for type, nodes in zip(element_types, element_nodes):
                    line_nodes = np.array(nodes, dtype=int).reshape(-1, 2)
                    boundary_edges.extend(line_nodes.tolist())

            self.boundary_edges[boundary_name] = boundary_edges

        # close out Gmsh API
        gmsh.finalize()

    def _convert_indices(self):
        """
        Convert cells and boundaries from Gmsh tag to Python array indices
        """

        # convert cell node tags to indices
        self.cells = [[self.tag_to_idx[node] for node in cell] for cell in self.cells]

        # convert boundary edge node tags to indices
        for name, edges in self.boundary_edges.items():
            self.boundary_edges[name] = [[self.tag_to_idx[node_1], self.tag_to_idx[node_2]] for node_1, node_2 in edges]

    def _build_connectivity(self):
        '''
        Determine mesh connectivity:
        - self.internal_faces = (node_1, node_2, cell_1, cell_2)
        - self.boundary_faces = (node_1, node_2, cell, boundary_name)         
        '''

        # build a mapping from edges to the cells that share them
        edge_to_cells = defaultdict(list)
        for cell_idx, cell in enumerate(self.cells):
            for i in range(4):
                node_1 = cell[i]
                node_2 = cell[(i+1) % 4]
                key = tuple(sorted((node_1, node_2)))
                edge_to_cells[key].append(cell_idx)

        # build a mapping from edges to boundary names
        edge_to_name = defaultdict(list)
        for name, edges in self.boundary_edges.items():
            for node_1, node_2 in edges:
                key = tuple(sorted((node_1, node_2)))
                edge_to_name[key] = name

        # determine internal and boundary faces
        self.internal_faces = []
        self.boundary_faces = [] 

        for (node_1, node_2), cells in edge_to_cells.items():
            if len(cells) == 2:
                cell_1, cell_2 = sorted(cells)
                self.internal_faces.append((node_1, node_2, cell_1, cell_2))

            elif len(cells) == 1:
                boundary_name = edge_to_name.get((node_1, node_2))
                self.boundary_faces.append((node_1, node_2, cells[0], boundary_name))

        # count the number of internal and boundary faces
        self.n_internal = len(self.internal_faces)
        self.n_boundary = len(self.boundary_faces)

        for edge, cells in edge_to_cells.items():
            if len(cells) > 2:
                print("Non-manifold edge:", edge, cells)

    def _compute_geom_params(self):
        '''
        Compute the geometric parameters of the mesh:
        - self.cell_centroids = (x, y)
        - self.cell_areas = area
        - self.face_normals = {(node_1, node_2, cell_1, cell_2/boundary_name): np.array([nx, ny])}
        - self.face_lengths = {(node_1, node_2, cell_1, cell_2/boundary_name): edge_length}
        '''

        # initialize arrays for cell centroids and areas
        self.cell_centroids = np.zeros((self.n_cells, 2))
        self.cell_areas = np.zeros(self.n_cells)

        # compute cell centroids and areas
        for cell_idx, cell in enumerate(self.cells):
            cell_pts = self.node_coords[cell]
            self.cell_centroids[cell_idx] = np.mean(cell_pts, axis=0)

            # shoelace formula for area of a quadrilateral
            self.cell_areas[cell_idx] = (1/2) * abs(
                cell_pts[0,0]*cell_pts[1,1] - cell_pts[1,0]*cell_pts[0,1] +
                cell_pts[1,0]*cell_pts[2,1] - cell_pts[2,0]*cell_pts[1,1] +
                cell_pts[2,0]*cell_pts[3,1] - cell_pts[3,0]*cell_pts[2,1] +
                cell_pts[3,0]*cell_pts[0,1] - cell_pts[0,0]*cell_pts[3,1]
            )

        # initialize dictionaries for face centroids, normals, and lengths
        self.face_centroids = {}
        self.face_normals = {}
        self.face_lengths = {}

        # compute face centroids, normals, and lengths for internal faces
        for internal_face in self.internal_faces:

            # collect nodes and cell index and associated points
            node_1, node_2, cell_1, cell_2 = internal_face
            point_1, point_2 = self.node_coords[node_1], self.node_coords[node_2]

            # compute edge centroid, vector and length
            edge_centroid = (1/2) * (point_1 + point_2)
            edge_vector = point_2 - point_1
            edge_length = np.linalg.norm(edge_vector)

            # determine perpendicular normal vector
            nx = -edge_vector[1] / edge_length
            ny =  edge_vector[0] / edge_length

            # check that normal faces away from cell centroid
            if np.dot(edge_centroid - self.cell_centroids[cell_1], (nx, ny)) < 0: 
                nx, ny = -nx, -ny

            # use a key for faces that contains face nodes and connecting cells
            key = (node_1, node_2, cell_1, cell_2)

            # store face centroid, normal, and length
            self.face_centroids[key] = edge_centroid
            self.face_normals[key] = np.array([nx, ny])
            self.face_lengths[key] = edge_length

        # compute face centroids, normals, and lengths for boundary faces
        for boundary_face in self.boundary_faces:

            # collect nodes and cell index and associated points
            node_1, node_2, cell, boundary_name = boundary_face
            point_1, point_2 = self.node_coords[node_1], self.node_coords[node_2]

            # compute edge centroid, vector and length
            edge_centroid = 0.5 * (point_1 + point_2)
            edge_vector = point_2 - point_1
            edge_length = np.linalg.norm(edge_vector)

            # determine perpendicular normal vector
            nx = -edge_vector[1] / edge_length
            ny =  edge_vector[0] / edge_length

            # check that normal faces away from cell centroid
            if np.dot(edge_centroid - self.cell_centroids[cell], (nx, ny)) < 0:
                nx, ny = -nx, -ny

            # use a key for faces that contains face nodes and connecting cells
            key = (node_1, node_2, cell, boundary_name)

            # store face centroid, normal, and length
            self.face_centroids[key] = edge_centroid
            self.face_normals[key] = np.array([nx, ny])
            self.face_lengths[key] = edge_length

    def _determine_node_cells(self):
        '''
        Determine the cells touching a node (needed for Green-Gauss node-based gradient)
        '''

        # Initialize an empty list for every node
        self.node_cells = {node_idx: [] for node_idx in range(len(self.node_coords))}

        # Loop through every cell
        for cell_idx, cell in enumerate(self.cells):

            # Add this cell to every node belonging to the cell
            for node_idx in cell:
                self.node_cells[node_idx].append(cell_idx)

    def _compute_wall_distance(self):
        """
        Determine distance from each cell centroid to the nearest wall face:
        - self.wall_distance : (n_cells)
        """

        def _point_to_segment_distance(P, A, B):     
            """
            Compute shortest distance from point P to line segment A–B.     
            
            Handles projection falling outside [A, B] by clamping to endpoints [A, B].   
            
            Parameters:
            - P: Cell centroid [x, y]
            - A: First node of wall face [x, y]
            - B: Second node of wall face [x, y]
            """

            AB = B - A      # AB vector
            AP = P - A      # AP vector
            denom = AB @ AB # squared length of AB

            t = (AP @ AB) / denom    # fractional position along AB where the perpendicular projection of P lands   
            t = np.clip(t, 0.0, 1.0) # clip to segment [A, B] to handle projection outside segment    

            d = np.linalg.norm(AP - (t * AB)) # compute distance from P to the closest point on segment AB
            
            return d

        # identify wall boundary faces (i.e. "no-slip-wall")
        wall_faces = [(n1, n2, cell, name) for (n1, n2, cell, name) in self.boundary_faces if name == "no-slip-wall"]

        # construct KD-tree (data structure designed for efficient nearby point search)
        wall_centroids = np.array([self.face_centroids[(n1, n2, cell, name)] for (n1, n2, cell, name) in wall_faces])
        tree = cKDTree(wall_centroids)
        _, idxs = tree.query(self.cell_centroids, k=3)

        # determine shortest distance to wall from the 'k' nearest candidates
        self.wall_distance = np.empty(self.n_cells) # initialize array to store wall distance for every cell

        for cell_idx, cell_centroid in enumerate(self.cell_centroids): # loop through every cell centroid
            
            d_min = np.inf
            
            # loop through the nearest faces (or face for k=1) for a given cell centroid
            for face_idx in idxs[cell_idx]:

                n1, n2, _, _ = wall_faces[face_idx] # return the nodes of the nearest wall centroid of the current cell centroid

                d = _point_to_segment_distance(cell_centroid, self.node_coords[n1], self.node_coords[n2]) # computes distance from centroid to candidate wall face

                if d < d_min: d_min = d
            
            self.wall_distance[cell_idx] = d_min