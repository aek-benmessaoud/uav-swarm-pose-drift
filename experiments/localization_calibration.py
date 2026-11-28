"""Monte Carlo calibration of holonomic UAV odometry noise."""

import json

import numpy as np


REFERENCE_DISTANCE_M = 100.0
CALIBRATION_DISTANCES_M = (25, 50, 100, 200, 400)


def _position_error_trajectories(sigma_p_m, sigma_psi_rad, translation_z,
                                 heading_z, distances_m):
    trajectory_count, max_steps = translation_z.shape[:2]
    heading_noise = sigma_psi_rad * heading_z
    headings = np.zeros_like(heading_noise)
    if max_steps > 1:
        headings[:, 1:] = np.cumsum(heading_noise[:, :-1], axis=1)

    cosine = np.cos(headings)
    sine = np.sin(headings)
    noise_x_body = sigma_p_m * translation_z[:, :, 0]
    noise_y_body = sigma_p_m * translation_z[:, :, 1]
    step_x = cosine * (1.0 + noise_x_body) - sine * noise_y_body
    step_y = sine * (1.0 + noise_x_body) + cosine * noise_y_body
    position_x = np.cumsum(step_x, axis=1)
    position_y = np.cumsum(step_y, axis=1)

    errors = {}
    for distance in distances_m:
        step = int(distance)
        dx = position_x[:, step - 1] - distance
        dy = position_y[:, step - 1]
        errors[distance] = np.column_stack((dx, dy))
    return errors


def _rms_at_reference(sigma_p_m, sigma_psi_rad, translation_z,
                      heading_z):
    errors = _position_error_trajectories(
        sigma_p_m, sigma_psi_rad, translation_z, heading_z,
        (int(REFERENCE_DISTANCE_M),),
    )[int(REFERENCE_DISTANCE_M)]
    return float(np.sqrt(np.mean(np.sum(errors * errors, axis=1))))


def _calibrate_heading_sigma(target_component_rms_m, translation_z,
                             heading_z):
    low = 0.0
    high = 1e-6
    while _rms_at_reference(0.0, high, translation_z, heading_z) < (
            target_component_rms_m):
        high *= 2.0
    for _ in range(60):
        middle = (low + high) / 2.0
        measured = _rms_at_reference(
            0.0, middle, translation_z, heading_z
        )
        if measured < target_component_rms_m:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def calibrate_motion_noise(epsilon, trajectory_count=1000, seed=73021):
    """Calibrate translation and heading noise for a 100 m RMS error target.

    A straight eastbound dead-reckoning path is used. The initial pose is exact,
    heading increments are applied after each translation, and translation
    noise is isotropic in the body frame.
    """
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must be between 0 and 1")
    if trajectory_count < 1000:
        raise ValueError("at least 1000 Monte Carlo trajectories are required")

    max_steps = max(CALIBRATION_DISTANCES_M)
    rng = np.random.default_rng(seed)
    translation_z = rng.standard_normal((trajectory_count, max_steps, 2))
    heading_z = rng.standard_normal((trajectory_count, max_steps))

    target_rms = epsilon * REFERENCE_DISTANCE_M
    component_target_rms = target_rms / np.sqrt(2.0)
    sigma_p_m = component_target_rms / np.sqrt(
        2.0 * REFERENCE_DISTANCE_M
    )
    sigma_psi_rad = _calibrate_heading_sigma(
        component_target_rms, translation_z, heading_z
    )

    translation_only = _position_error_trajectories(
        sigma_p_m, 0.0, translation_z, heading_z,
        CALIBRATION_DISTANCES_M,
    )
    heading_only = _position_error_trajectories(
        0.0, sigma_psi_rad, translation_z, heading_z,
        CALIBRATION_DISTANCES_M,
    )
    combined = _position_error_trajectories(
        sigma_p_m, sigma_psi_rad, translation_z, heading_z,
        CALIBRATION_DISTANCES_M,
    )

    def rms_by_distance(errors):
        return {
            distance: float(np.sqrt(np.mean(np.sum(error * error, axis=1))))
            for distance, error in errors.items()
        }

    translation_rms = rms_by_distance(translation_only)
    heading_rms = rms_by_distance(heading_only)
    combined_rms = rms_by_distance(combined)
    return {
        "epsilon": float(epsilon),
        "reference_distance_m": REFERENCE_DISTANCE_M,
        "trajectory_count": int(trajectory_count),
        "sigma_p_m": float(sigma_p_m),
        "sigma_psi_rad": float(sigma_psi_rad),
        "sigma_psi_deg": float(np.degrees(sigma_psi_rad)),
        "target_rms_100m": float(target_rms),
        "translation_rms_by_distance_m": translation_rms,
        "heading_rms_by_distance_m": heading_rms,
        "combined_rms_by_distance_m": combined_rms,
        "translation_mse_share_100m": float(
            translation_rms[100] ** 2 / target_rms ** 2
        ),
        "heading_mse_share_100m": float(
            heading_rms[100] ** 2 / target_rms ** 2
        ),
    }


def calibrate_all_motion_noise(trajectory_count=1000, seed=73021):
    """Calibrate the required 0.5%, 1%, and 3% dead-reckoning targets."""
    return {
        epsilon: calibrate_motion_noise(
            epsilon, trajectory_count=trajectory_count,
            seed=seed + index,
        )
        for index, epsilon in enumerate((0.005, 0.01, 0.03))
    }


if __name__ == "__main__":
    print(json.dumps(calibrate_all_motion_noise(), indent=2, sort_keys=True))
