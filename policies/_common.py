"""
Shared low-level helpers used by all policies.

These helpers are LEAK-FREE: they only use env.local_* / knowledge
interface. Unknown cells (not marked as obstacles) are treated as free.
"""

import numpy as np


def valid_neighbors_local(env, agent_id, r, c, include_stay=False):
    """
    Valid moves using the agent's LOCAL obstacle memory.
    Unknown cells are considered free unless marked obstacle.
    Returns list of (action, nr, nc).
    """
    obs = env.get_obstacle_knowledge(agent_id)
    gs = env.grid_size
    moves = [
        (0, -1, 0),   # up
        (1, 1, 0),    # down
        (2, 0, -1),   # left
        (3, 0, 1),    # right
    ]
    if include_stay:
        moves.append((4, 0, 0))

    out = []
    for action, dr, dc in moves:
        nr, nc = r + dr, c + dc
        if 0 <= nr < gs and 0 <= nc < gs and not obs[nr, nc]:
            out.append((action, nr, nc))
    return out


def _mark_fallback(env, agent_id, value):
    """Log-only: record whether the latest explore_action for this agent came
    from a fallback (BFS exhausted -> random move). Consumed by trace logging
    only; never read by any policy, so behavior is unchanged. Tolerates
    env-like proxies that do not carry the flag."""
    flags = getattr(env, "frontier_fallback_last", None)
    if flags is not None:
        flags[agent_id] = value


def explore_action(env, agent_id, rng, unvisited=None):
    """
    BFS towards the nearest locally-unvisited traversable cell.
    Fallback: random valid move (unknown cells are walkable).
    Returns (action, mode).

    Exhaustion cache: if a previous BFS exhausted (no reachable target) and
    neither the unvisited mask nor the obstacle knowledge changed, the
    component can only have shrunk, so the result is still "no reachable
    target" -> reuse the cached fallback (behavior-identical, rng stream
    unchanged because the fallback consumes rng exactly as the BFS path does).
    """
    r, c = env.agent_positions[agent_id]
    if unvisited is None:
        unvisited = env.get_local_unvisited_mask(agent_id)
    obs = env.get_obstacle_knowledge(agent_id)

    exhausted = getattr(env, "explore_exhausted", None)
    if exhausted is not None and exhausted[agent_id]:
        cached_unvisited_attr = getattr(env, "explore_exhausted_unvisited", None)
        cached_obs_attr = getattr(env, "explore_exhausted_obs", None)
        cached_u = (cached_unvisited_attr[agent_id]
                    if cached_unvisited_attr is not None else None)
        cached_o = (cached_obs_attr[agent_id]
                    if cached_obs_attr is not None else None)
        if (cached_u is not None and cached_o is not None
                and np.array_equal(cached_u, unvisited)
                and np.array_equal(cached_o, obs)):
            _mark_fallback(env, agent_id, True)
            neigh = valid_neighbors_local(env, agent_id, r, c, include_stay=True)
            if neigh:
                return int(rng.choice([a for a, _, _ in neigh])), "explore"
            return 4, "explore"

    if unvisited[r, c]:
        _mark_fallback(env, agent_id, False)
        return 4, "explore"
    fast_search = getattr(env, "fast_frontier_action", None)
    if fast_search is not None:
        action = fast_search(agent_id, r, c, unvisited, obs)
        if action is not None:
            _mark_fallback(env, agent_id, False)
            return int(action), "explore"
        exhausted = getattr(env, "explore_exhausted", None)
        if exhausted is not None:
            exhausted[agent_id] = True
        exhausted_unvisited = getattr(env, "explore_exhausted_unvisited", None)
        if exhausted_unvisited is not None:
            exhausted_unvisited[agent_id] = unvisited.copy()
        exhausted_obs = getattr(env, "explore_exhausted_obs", None)
        if exhausted_obs is not None:
            exhausted_obs[agent_id] = obs.copy()
        _mark_fallback(env, agent_id, True)
        neigh = valid_neighbors_local(
            env, agent_id, r, c, include_stay=True
        )
        if neigh:
            return int(rng.choice([a for a, _, _ in neigh])), "explore"
        return 4, "explore"

    gs = env.grid_size

    visited = np.zeros((gs, gs), dtype=bool)
    curdir = np.full((gs, gs), 4, dtype=np.int8)
    visited[r, c] = True
    cur = np.zeros((gs, gs), dtype=bool)
    cur[r, c] = True
    depth = 0

    while True:
        hit = cur & unvisited
        if hit.any():
            _mark_fallback(env, agent_id, False)
            tr, tc = np.argwhere(hit)[0]
            return int(curdir[tr, tc]), "explore"

        depth += 1
        nxt = np.zeros((gs, gs), dtype=bool)
        nxt[:-1, :] |= cur[1:, :]   # up
        nxt[1:, :] |= cur[:-1, :]   # down
        nxt[:, :-1] |= cur[:, 1:]   # left
        nxt[:, 1:] |= cur[:, :-1]   # right
        nxt &= ~obs & ~visited
        if not nxt.any():
            break

        # Per-direction masks of newly reached cells (child -> parent).
        mu = np.zeros((gs, gs), dtype=bool); mu[:-1, :] = cur[1:, :]; mu &= nxt
        md = np.zeros((gs, gs), dtype=bool); md[1:, :] = cur[:-1, :]; md &= nxt
        ml = np.zeros((gs, gs), dtype=bool); ml[:, :-1] = cur[:, 1:]; ml &= nxt
        mr = np.zeros((gs, gs), dtype=bool); mr[:, 1:] = cur[:, :-1]; mr &= nxt

        if depth == 1:
            cd = np.full((gs, gs), 4, dtype=np.int8)
            cd[mu] = 0
            cd[md] = np.where(cd[md] == 4, 1, cd[md])
            cd[ml] = np.where(cd[ml] == 4, 2, cd[ml])
            cd[mr] = np.where(cd[mr] == 4, 3, cd[mr])
            curdir = cd
        else:
            nd = np.full((gs, gs), 4, dtype=np.int8)
            cand = np.full((gs, gs), 4, dtype=np.int8)
            cand[:-1, :] = np.where(mu[:-1, :], curdir[1:, :], 4)
            nd = np.minimum(nd, cand)
            cand = np.full((gs, gs), 4, dtype=np.int8)
            cand[1:, :] = np.where(md[1:, :], curdir[:-1, :], 4)
            nd = np.minimum(nd, cand)
            cand = np.full((gs, gs), 4, dtype=np.int8)
            cand[:, :-1] = np.where(ml[:, :-1], curdir[:, 1:], 4)
            nd = np.minimum(nd, cand)
            cand = np.full((gs, gs), 4, dtype=np.int8)
            cand[:, 1:] = np.where(mr[:, 1:], curdir[:, :-1], 4)
            nd = np.minimum(nd, cand)
            curdir = nd

        visited |= nxt
        cur = nxt

    exhausted = getattr(env, "explore_exhausted", None)
    if exhausted is not None:
        exhausted[agent_id] = True
    exhausted_unvisited = getattr(env, "explore_exhausted_unvisited", None)
    if exhausted_unvisited is not None:
        exhausted_unvisited[agent_id] = unvisited.copy()
    exhausted_obs = getattr(env, "explore_exhausted_obs", None)
    if exhausted_obs is not None:
        exhausted_obs[agent_id] = obs.copy()
    _mark_fallback(env, agent_id, True)

    neigh = valid_neighbors_local(env, agent_id, r, c, include_stay=True)
    if neigh:
        return int(rng.choice([a for a, _, _ in neigh])), "explore"
    return 4, "explore"


def exploit_action(env, agent_id, rng):
    """
    Move to the KNOWN neighbor with the lowest BELIEF visit count
    (env.get_local_info()["visit"]: own visits, plus fused visits under
    comm_limited).
    Unknown cells are skipped for exploitation. Fallback: random move.
    Returns (action, mode).

    Score (exact): score = 1/(1 + visit[nr,nc]) + (0.1 if action != 4);
    the neighbor with the highest score is preferred, i.e. fewer visits
    first, with non-stay moves favored on ties.
    """
    r, c = env.agent_positions[agent_id]
    info = env.get_local_info(agent_id)
    visit = info["visit"].copy()
    obs = info["obs"]
    known = info["known"]

    visit[obs] = 999999
    best_actions = []
    best_score = -1.0

    for a, nr, nc in valid_neighbors_local(env, agent_id, r, c, include_stay=True):
        if not known[nr, nc]:
            continue
        score = 1.0 / (1.0 + visit[nr, nc])
        if a != 4:
            score += 0.1
        if score > best_score:
            best_score = score
            best_actions = [a]
        elif abs(score - best_score) < 1e-12:
            best_actions.append(a)

    if best_actions:
        return int(rng.choice(best_actions)), "exploit"

    neigh = valid_neighbors_local(env, agent_id, r, c, include_stay=True)
    if neigh:
        return int(rng.choice([a for a, _, _ in neigh])), "exploit"
    return 4, "exploit"
