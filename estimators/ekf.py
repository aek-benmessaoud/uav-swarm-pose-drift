"""Holonomic planar EKF and range-only cooperative measurement updates."""

import numpy as np


def wrap_angle(angle):
    """Wrap an angle into [-pi, pi)."""
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def motion_model(state, control_body, dt):
    state = np.asarray(state, dtype=np.float64)
    control_body = np.asarray(control_body, dtype=np.float64)
    if control_body.shape != (2,):
        raise ValueError("body-frame velocity must have shape (2,)")
    x, y, theta = state
    u_x, u_y = control_body
    cosine = np.cos(theta)
    sine = np.sin(theta)
    return np.asarray([
        x + (cosine * u_x - sine * u_y) * dt,
        y + (sine * u_x + cosine * u_y) * dt,
        wrap_angle(theta),
    ], dtype=np.float64)


def state_jacobian(state, control_body, dt):
    theta = float(state[2])
    u_x, u_y = np.asarray(control_body, dtype=np.float64)
    return np.asarray([
        [1.0, 0.0, (-np.sin(theta) * u_x - np.cos(theta) * u_y) * dt],
        [0.0, 1.0, (np.cos(theta) * u_x - np.sin(theta) * u_y) * dt],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def process_noise_jacobian(state):
    theta = float(state[2])
    return np.asarray([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def process_covariance(state, control_body, sigma_p, sigma_psi,
                       v_nominal):
    if v_nominal <= 0:
        raise ValueError("nominal speed must be positive")
    command_scale = float(
        np.linalg.norm(np.asarray(control_body, dtype=np.float64))
    ) / v_nominal
    covariance = np.diag([
        sigma_p ** 2 * command_scale ** 2,
        sigma_p ** 2 * command_scale ** 2,
        sigma_psi ** 2 * command_scale ** 2,
    ])
    g = process_noise_jacobian(state)
    return g @ covariance @ g.T


def predict(state, covariance, control_body, dt, sigma_p, sigma_psi,
            v_nominal):
    state = np.asarray(state, dtype=np.float64)
    covariance = np.asarray(covariance, dtype=np.float64)
    control_body = np.asarray(control_body, dtype=np.float64)
    f = state_jacobian(state, control_body, dt)
    q = process_covariance(
        state, control_body, sigma_p, sigma_psi, v_nominal
    )
    predicted_state = motion_model(state, control_body, dt)
    predicted_covariance = f @ covariance @ f.T + q
    predicted_covariance = 0.5 * (
        predicted_covariance + predicted_covariance.T
    )
    return predicted_state, predicted_covariance


def _range_linearization(state, neighbor_state):
    delta = np.asarray(state[:2]) - np.asarray(neighbor_state[:2])
    distance = float(np.linalg.norm(delta))
    if distance <= np.finfo(np.float64).eps:
        return None, None, 0.0
    direction = delta / distance
    h = np.asarray([[direction[0], direction[1], 0.0]], dtype=np.float64)
    return h, direction, distance


def _joseph_update(state, covariance, h, innovation, measurement_variance):
    innovation_variance = float(
        (h @ covariance @ h.T)[0, 0] + measurement_variance
    )
    if np.isfinite(innovation_variance) and innovation_variance <= 1e-15:
        return np.asarray(state, dtype=np.float64).copy(), np.asarray(
            covariance, dtype=np.float64
        ).copy()
    if not np.isfinite(innovation_variance) or innovation_variance < 0:
        raise FloatingPointError("range innovation covariance is not positive")
    gain = covariance @ h.T / innovation_variance
    updated_state = np.asarray(state, dtype=np.float64) + (
        gain[:, 0] * float(innovation)
    )
    updated_state[2] = wrap_angle(updated_state[2])
    identity_minus_kh = np.eye(3) - gain @ h
    updated_covariance = (
        identity_minus_kh @ covariance @ identity_minus_kh.T
        + measurement_variance * (gain @ gain.T)
    )
    updated_covariance = 0.5 * (
        updated_covariance + updated_covariance.T
    )
    return updated_state, updated_covariance


CI_WEIGHT_MIN = 0.05
CI_WEIGHT_MAX = 0.95
CI_COARSE_GRID = 91
CI_FINE_GRID = 41
CI_REFINEMENTS = 3


def _ci_trace_grid(covariance, h, sigma_range, neighbor_variance, weights):
    """Exact Joseph-update traces for a vector of CI weights.

    ``weights`` are covariance-inflation factors w in (0, 1).  The Joseph
    form is evaluated explicitly for every candidate, so the selected
    weight is the one that minimises the trace that is actually returned.
    """
    weights = np.asarray(weights, dtype=np.float64)
    inflated = covariance[None, :, :] / weights[:, None, None]
    measurement_variance = (
        float(sigma_range) ** 2 + neighbor_variance / (1.0 - weights)
    )
    covariance_h = inflated @ h.T
    innovation_variance = (
        (h @ covariance_h)[:, 0, 0] + measurement_variance
    )
    valid = np.isfinite(innovation_variance) & (innovation_variance > 0.0)
    gain = np.zeros_like(covariance_h)
    gain[valid] = covariance_h[valid] / innovation_variance[valid, None, None]
    identity_minus_kh = np.eye(3)[None, :, :] - gain @ h
    updated = (
        identity_minus_kh @ inflated
        @ np.transpose(identity_minus_kh, (0, 2, 1))
        + measurement_variance[:, None, None]
        * (gain @ np.transpose(gain, (0, 2, 1)))
    )
    traces = np.trace(updated, axis1=1, axis2=2)
    traces[~valid] = np.inf
    return traces


def update_range(state, covariance, neighbor_state, neighbor_covariance,
                 measured_range, sigma_range, variant="inflation",
                 filter="ci"):
    """Update one pose from a range measurement and a neighbor snapshot.

    ``variant`` selects the nominal range-update family: ``inflation`` uses
    the conservative variance-inflation update (the A control), while ``ci``
    uses the scalar-weight covariance-intersection search (the B filter).

    ``filter`` is the filter-ablation axis and is applied on top of the variant:

    ``ci``
        Default.  For ``variant="ci"`` the return value's third element is
        the selected CI weight, or ``None`` when the explicit skip action
        wins because no candidate reduces ``trace(P)``.  For
        ``variant="inflation"`` this is the unchanged A path.
    ``ci_no_skip``
        Use the CI search but always apply the best finite weight, even when
        ``best_trace >= prior_trace``.  Requires ``variant="ci"``.
    ``naive``
        Standard Joseph range update with measurement variance
        ``sigma_range**2`` only: the neighbor pose is treated as known and no
        CI weight is searched.  Every finite update is applied.
    """
    if filter not in ("ci", "naive", "ci_no_skip"):
        raise ValueError(f"unknown range-update filter: {filter}")
    if filter == "ci_no_skip" and variant != "ci":
        raise ValueError(
            "filter='ci_no_skip' requires variant='ci' "
            "(the CI search is not available for the inflation path)"
        )
    state = np.asarray(state, dtype=np.float64)
    covariance = np.asarray(covariance, dtype=np.float64)
    neighbor_state = np.asarray(neighbor_state, dtype=np.float64)
    neighbor_covariance = np.asarray(neighbor_covariance, dtype=np.float64)
    h, direction, predicted_range = _range_linearization(
        state, neighbor_state
    )
    if h is None:
        return (
            state.copy(), covariance.copy(),
            1.0 if variant in ("inflation", "naive") else None,
        )

    neighbor_variance = float(
        direction @ neighbor_covariance[:2, :2] @ direction
    )
    neighbor_variance = max(neighbor_variance, 0.0)
    innovation = float(measured_range) - predicted_range
    inflation_r = float(sigma_range) ** 2 + neighbor_variance

    if variant == "naive" or filter == "naive":
        # Naive cooperative update: the neighbor pose is treated as known,
        # so the measurement variance contains only the range noise.
        updated_state, updated_covariance = _joseph_update(
            state, covariance, h, innovation, float(sigma_range) ** 2
        )
        return updated_state, updated_covariance, 1.0
    if variant == "inflation":
        updated_state, updated_covariance = _joseph_update(
            state, covariance, h, innovation, inflation_r
        )
        return updated_state, updated_covariance, 1.0
    if variant != "ci":
        raise ValueError(f"unknown range update variant: {variant}")

    prior_trace = float(np.trace(covariance))
    weights = np.linspace(CI_WEIGHT_MIN, CI_WEIGHT_MAX, CI_COARSE_GRID)
    traces = _ci_trace_grid(
        covariance, h, sigma_range, neighbor_variance, weights
    )
    best_index = int(np.argmin(traces))
    step = float(weights[1] - weights[0])
    lo = max(CI_WEIGHT_MIN, weights[best_index] - step)
    hi = min(CI_WEIGHT_MAX, weights[best_index] + step)
    for _ in range(CI_REFINEMENTS):
        weights = np.linspace(lo, hi, CI_FINE_GRID)
        traces = _ci_trace_grid(
            covariance, h, sigma_range, neighbor_variance, weights
        )
        best_index = int(np.argmin(traces))
        step = float(weights[1] - weights[0])
        lo = max(CI_WEIGHT_MIN, weights[best_index] - step)
        hi = min(CI_WEIGHT_MAX, weights[best_index] + step)
    best_weight = float(weights[best_index])
    best_trace = float(traces[best_index])
    if not np.isfinite(best_trace):
        return state.copy(), covariance.copy(), None
    if filter == "ci" and not best_trace < prior_trace:
        return state.copy(), covariance.copy(), None

    inflated_covariance = covariance / best_weight
    measurement_variance = (
        float(sigma_range) ** 2
        + neighbor_variance / (1.0 - best_weight)
    )
    new_state, new_covariance = _joseph_update(
        state, inflated_covariance, h, innovation, measurement_variance
    )
    return new_state, new_covariance, best_weight

def update_position(state, covariance, measured_xy, measurement_cov):
    """Linear Joseph update from an absolute (map-frame) position fix."""
    H = np.zeros((2, 3))
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    R = np.asarray(measurement_cov, dtype=np.float64)
    innovation = np.asarray(measured_xy, dtype=np.float64) - state[:2]
    S = H @ covariance @ H.T + R
    K = covariance @ H.T @ np.linalg.inv(S)
    new_state = state + K @ innovation
    new_state[2] = wrap_angle(new_state[2])
    I_KH = np.eye(3) - K @ H
    new_cov = I_KH @ covariance @ I_KH.T + K @ R @ K.T
    new_cov = 0.5 * (new_cov + new_cov.T)
    return new_state, new_cov
