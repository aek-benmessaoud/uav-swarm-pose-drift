"""Frontier exploration weighted by estimated information gain.

The policy ranks each reachable unvisited component by

    information_gain_per_step = component_size / (distance_to_component + 1)

where ``component_size`` is the number of locally-unvisited cells in the
component and ``distance_to_component`` is the shortest-path distance (in
grid cells) from the agent to the nearest cell of that component.  The agent
then takes the first step toward the nearest cell of the highest-scoring
component.

It is a frontier BFS weighted by the estimated information gain (the number
of unseen cells accessible through the path).  Distances are obtained from a cached sparse grid graph and a C
Dijkstra/BFS pass (``scipy.sparse.csgraph``), so the policy remains leak-free
and deterministic for a fixed rng seed without paying for a Python-level
full-grid BFS at every decision.
"""

import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from policies._common import explore_action


# 4-connectivity matches the movement model (no diagonal moves).
_STRUCTURE_4 = np.asarray(
    [[False, True, False],
     [True, True, True],
     [False, True, False]],
    dtype=bool,
)


def _grid_graph(free, grid_size):
    """Undirected 4-neighbour grid graph over ``free`` cells."""
    indices = np.arange(grid_size * grid_size, dtype=np.int32).reshape(
        grid_size, grid_size
    )

    horizontal = free[:, :-1] & free[:, 1:]
    rows = indices[:, :-1][horizontal]
    cols = indices[:, 1:][horizontal]

    vertical = free[:-1, :] & free[1:, :]
    rows = np.concatenate((rows, indices[:-1, :][vertical]))
    cols = np.concatenate((cols, indices[1:, :][vertical]))

    data = np.ones(rows.size, dtype=np.int8)
    return csr_matrix(
        (data, (rows, cols)),
        shape=(grid_size * grid_size, grid_size * grid_size),
        dtype=np.int8,
    )


class FrontierUtilityPolicy:
    def __init__(self, seed=None, fov_radius=5):
        self.rng = np.random.default_rng(seed)
        self.fov_radius = fov_radius
        self._graph_key = None
        self._graph = None

    def _fallback(self, env, agent_id):
        action, _ = explore_action(env, agent_id, self.rng)
        return int(action), "frontier_utility", "explore", None

    def _get_graph(self, obstacles, row, col, grid_size):
        root = row * grid_size + col
        key = obstacles.tobytes()
        if obstacles[row, col]:
            key += root.to_bytes(4, byteorder="little")
        if key != self._graph_key:
            free = ~obstacles
            free[row, col] = True
            self._graph = _grid_graph(free, grid_size)
            self._graph_key = key
        return self._graph, root

    @staticmethod
    def _distance_pass(graph, root, limit):
        distances, predecessors = dijkstra(
            graph,
            directed=False,
            indices=root,
            return_predecessors=True,
            unweighted=True,
            limit=limit,
        )
        return distances, predecessors

    @staticmethod
    def _best_component(distances, flat_labels, sizes, count, grid_size):
        reachable = np.isfinite(distances)
        distance_cells = np.full(
            grid_size * grid_size, -1, dtype=np.int32
        )
        distance_cells[reachable] = np.rint(
            distances[reachable]
        ).astype(np.int32)

        valid_labels = flat_labels > 0
        valid_distance = valid_labels & (distance_cells >= 0)
        nearest = np.full(
            count + 1, np.iinfo(np.int32).max, dtype=np.int32
        )
        np.minimum.at(
            nearest,
            flat_labels[valid_distance],
            distance_cells[valid_distance],
        )

        best_id = None
        best_key = None
        for component_id in range(1, count + 1):
            size = int(sizes[component_id])
            distance = int(nearest[component_id])
            if size <= 0 or distance < 0:
                continue
            score = size / (distance + 1.0)
            # Prefer higher gain/step; break ties by larger component and
            # then by shorter distance (deterministic component order).
            key = (score, size, -distance)
            if best_key is None or key > best_key:
                best_key = key
                best_id = component_id
        return best_id, best_key, nearest, distance_cells

    def select_action(self, env, agent_id):
        env.update_local_memory(agent_id, self.fov_radius)
        row, col = env.agent_positions[agent_id]
        unvisited = env.get_local_unvisited_mask(agent_id)

        # Standing on an unseen cell reveals it now; do not move first.
        if unvisited[row, col]:
            return 4, "frontier_utility", "explore", None

        obstacles = env.get_obstacle_knowledge(agent_id)
        grid_size = env.grid_size
        graph, root = self._get_graph(
            obstacles, row, col, grid_size
        )

        candidates = unvisited
        if not candidates.any():
            return self._fallback(env, agent_id)
        labels, count = label(candidates, structure=_STRUCTURE_4)
        if count == 0:
            return self._fallback(env, agent_id)
        flat_labels = labels.ravel()
        valid_labels = flat_labels > 0
        sizes = np.bincount(
            flat_labels[valid_labels], minlength=count + 1
        )
        total_unvisited = int(sizes[1:].sum())

        # First solve only a local radius.  A component whose nearest cell is
        # farther than ``limit`` can score at most
        # ``total_unvisited / (limit + 1)``; if the best local score is
        # already strictly larger, no farther component can win.
        limit = max(8, grid_size // 4)
        distances, predecessors = self._distance_pass(
            graph, root, limit
        )
        best_id, best_key, nearest, distance_cells = self._best_component(
            distances, flat_labels, sizes, count, grid_size
        )
        best_score = best_key[0] if best_key is not None else 0.0
        if total_unvisited / (limit + 1.0) >= best_score:
            distances, predecessors = self._distance_pass(
                graph, root, np.inf
            )
            best_id, best_key, nearest, distance_cells = (
                self._best_component(
                    distances, flat_labels, sizes, count, grid_size
                )
            )

        if best_id is None:
            return self._fallback(env, agent_id)

        target_mask = (
            (flat_labels == best_id)
            & (distance_cells == nearest[best_id])
        )
        targets = np.flatnonzero(target_mask)
        if targets.size == 0:
            return self._fallback(env, agent_id)
        target = int(targets[0])

        # Walk the predecessor chain back to the root; the last node before
        # the root is the first step.
        node = target
        parent = int(predecessors[node])
        while parent != root:
            if parent < 0:
                return self._fallback(env, agent_id)
            node = parent
            parent = int(predecessors[node])

        target_row, target_col = divmod(node, grid_size)
        dr = target_row - row
        dc = target_col - col
        if dr == -1 and dc == 0:
            action = 0
        elif dr == 1 and dc == 0:
            action = 1
        elif dr == 0 and dc == -1:
            action = 2
        elif dr == 0 and dc == 1:
            action = 3
        else:
            return self._fallback(env, agent_id)
        return action, "frontier_utility", "explore", None
