import numpy as np


def fleet_knowledge(maps, traversable):
    seen_fleet = np.zeros_like(list(maps.values())[0][0], dtype=bool)
    obs_fleet = np.zeros_like(seen_fleet)
    counts = []
    for seen, obs, visit in maps.values():
        seen_fleet |= seen
        obs_fleet |= obs
        counts.append(int(np.sum(seen & ~obs)))
    k_fleet = float(np.sum(seen_fleet & ~obs_fleet)) / float(traversable)
    k_mean = float(np.mean(counts)) / float(traversable)
    return k_fleet, k_mean, k_fleet - k_mean


def test_identical_maps():
    grid = (10, 10)
    trav = 99  # one obstacle fixed
    obs = np.zeros(grid, dtype=bool)
    obs[0, 0] = True
    seen = np.ones(grid, dtype=bool)
    seen[0, 0] = True
    maps = {i: (seen.copy(), obs.copy(), np.zeros(grid, dtype=int)) for i in range(6)}
    kf, km, dk = fleet_knowledge(maps, trav)
    assert abs(kf - 1.0) < 1e-9
    assert abs(km - 1.0) < 1e-9
    assert abs(dk - 0.0) < 1e-9


def test_disjoint_maps():
    grid = (6, 6)  # 36 cells, 6 agents x 6 cells
    trav = 36
    maps = {}
    idx = 0
    for i in range(6):
        seen = np.zeros(grid, dtype=bool)
        obs = np.zeros(grid, dtype=bool)
        # each agent sees 6 cells
        for j in range(6):
            r = (i * 6 + j) // 6
            c = (i * 6 + j) % 6
            seen[r, c] = True
        maps[i] = (seen, obs, np.zeros(grid, dtype=int))
    kf, km, dk = fleet_knowledge(maps, trav)
    assert abs(kf - 1.0) < 1e-9
    assert abs(km - 1.0/6.0) < 1e-9
    assert abs(dk - 5.0/6.0) < 1e-9


def test_partial_maps():
    grid = (10, 10)
    trav = 100
    obs = np.zeros(grid, dtype=bool)
    full_seen = np.ones(grid, dtype=bool)
    half_seen = np.zeros(grid, dtype=bool)
    half_seen[:5, :] = True
    maps = {}
    for i in range(4):
        maps[i] = (full_seen.copy(), obs.copy(), np.zeros(grid, dtype=int))
    for i in range(4, 6):
        maps[i] = (half_seen.copy(), obs.copy(), np.zeros(grid, dtype=int))
    kf, km, dk = fleet_knowledge(maps, trav)
    assert abs(kf - 1.0) < 1e-9
    assert abs(km - 0.833333) < 1e-6
    assert abs(dk - 0.166667) < 1e-6
