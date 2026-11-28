"""Protocol constants shared by the simulator, the runners and the tests.

Localization noise parameters are read from configs/localization.yaml.
"""

from pathlib import Path

import yaml

_LOCALIZATION_CONFIG_PATH = (
    Path(__file__).resolve().parent / "configs" / "localization.yaml"
)
with _LOCALIZATION_CONFIG_PATH.open("r", encoding="utf-8") as _stream:
    _localization_config = yaml.safe_load(_stream)
if not isinstance(_localization_config, dict):
    raise ValueError(f"invalid localization config: {_LOCALIZATION_CONFIG_PATH}")

# ==================== ENVIRONMENT DEFAULTS ====================
GRID_SIZE = 100
DEFAULT_FOV_RADIUS = 5
DEFAULT_OBSTACLE_RATIO = 0.05
NUM_AGENTS = 6

# ==================== EXPERIMENT RIGOR ====================
MAX_STEPS = 10000
NUM_RUNS = 30
BASE_SEED = 0
# Seed stride: run r uses env_seed = BASE_SEED + r * SEED_STRIDE.
# All methods share the SAME env seed per run index (paired at map level).
SEED_STRIDE = 1000

# ==================== LOCALIZATION MODEL ====================
GRID_ROWS = int(_localization_config["grid_rows"])
GRID_COLS = int(_localization_config["grid_cols"])
CELL_SIZE_M = float(_localization_config["cell_size_m"])
V_PHYSICAL_MPS = float(_localization_config["v_physical_mps"])
V_NOMINAL_SIM_CELLS_PER_STEP = float(
    _localization_config["v_nominal_sim_cells_per_step"]
)
LOCALIZATION_DT_S = CELL_SIZE_M / V_PHYSICAL_MPS
LOCALIZATION_ERROR_EPSILON = float(
    _localization_config["reference_error_epsilon"]
)
SIGMA_P_M = float(_localization_config["sigma_p_m"])
SIGMA_PSI_RAD = float(_localization_config["sigma_psi_rad"])
SIGMA_RANGE_M = float(_localization_config["sigma_range_m"])
LOCALIZATION_SIGMA_PAIRS = {
    float(epsilon): (
        float(pair["sigma_p_m"]),
        float(pair["sigma_psi_rad"]),
    )
    for epsilon, pair in _localization_config["epsilon_pairs"].items()
}
if set(LOCALIZATION_SIGMA_PAIRS) != {0.005, 0.01, 0.03}:
    raise ValueError(
        "localization epsilon_pairs must define exactly 0.005, 0.01, 0.03"
    )
if any(
        sigma_p < 0.0 or sigma_psi < 0.0
        for sigma_p, sigma_psi in LOCALIZATION_SIGMA_PAIRS.values()
):
    raise ValueError("localization epsilon_pairs contain negative noise")
INITIAL_POSE_COVARIANCE = (
    float(_localization_config["initial_covariance"]["x_m2"]),
    float(_localization_config["initial_covariance"]["y_m2"]),
    float(_localization_config["initial_covariance"]["theta_rad2"]),
)
if GRID_ROWS != GRID_SIZE or GRID_COLS != GRID_SIZE:
    raise ValueError(
        "localization grid dimensions must each match the 100x100 grid"
    )
if GRID_ROWS * GRID_COLS != 100 * 100:
    raise ValueError("localization grid must contain exactly 100x100 cells")
if CELL_SIZE_M <= 0 or V_PHYSICAL_MPS <= 0:
    raise ValueError("localization cell size and speed must be positive")
if V_NOMINAL_SIM_CELLS_PER_STEP <= 0:
    raise ValueError("nominal simulator speed must be positive")
if not 0.0 < LOCALIZATION_ERROR_EPSILON < 1.0:
    raise ValueError("reference localization error epsilon must be in (0, 1)")
if SIGMA_P_M < 0 or SIGMA_PSI_RAD < 0 or SIGMA_RANGE_M <= 0:
    raise ValueError("localization noise standard deviations are invalid")

# ==================== INFO MODEL ====================
# comm_limited: limited-range communication, rendezvous (proximity) fusion.
#   Agents share their maps ONLY when within COMM_RANGE. Default model.
# pure_local : agent sees only its own visits + FOV (zero communication).
# fov_perfect: agent has perfect global knowledge (ablation / upper bound).
INFO_MODEL = "comm_limited"
INFO_MODEL_PURE_LOCAL = "pure_local"
INFO_MODEL_ABLATION = "fov_perfect"

# ==================== COMMUNICATION (comm_limited) ====================
# Proximity-triggered fusion: two agents within COMM_RANGE (Euclidean, in
# grid cells) exchange maps each step. R = FOV by default; ablation R=1.5xFOV.
COMM_RANGE = float(DEFAULT_FOV_RADIUS)
COMM_RANGE_ABLATION = 1.5 * float(DEFAULT_FOV_RADIUS)

# ==================== NOISE DEFAULTS ====================
DEFAULT_P_MISS = 0.0
DEFAULT_SIGMA_LOC = 0.0

# ==================== POLICY HYPERPARAMETERS ====================
# Adaptive constant of the Chao-U rule alpha = U_norm / (U_norm + K).
ADAPTIVE_K = 0.5

# ==================== ALPHA SATURATION DIAGNOSTIC ====================
# A step is "saturated" if alpha >= ALPHA_SATURATION_FRAC * alpha_max,
# where alpha_max = 1/(1+K) for adaptive U-estimators.
ALPHA_SATURATION_FRAC = 0.9
# Alarm threshold: report a warning if the saturated-step fraction exceeds this.
ALPHA_SATURATION_ALARM = 0.70

# ==================== PARALLELIZATION ====================
NUM_WORKERS = 4

# ==================== CANONICAL METHOD NAMES ====================
# Revisit-persistent rules
METHOD_CHAO_U = "Chao-U"
METHOD_GREEDY = "Least-Visited Greedy"
# Frontier family
METHOD_FRONTIER = "Frontier"
METHOD_FRONTIER_REVISIT = "Frontier-Revisit"
METHOD_FRONTIER_UTILITY = "Frontier-Utility"
METHOD_FRONTIER_UA = "Frontier-UA"
# Oracle ablations (diagnostics, not fair baselines)
# Frontier targets taken from the TRUE visit map; belief obstacle map and EKF
# pose unchanged. Removes the comm_limited constraint on the visit map.
METHOD_FRONTIER_TRUEMAP = "Frontier-TrueMap"
# The agent knows the true traversable extent but keeps its own belief visit
# counts: removes "the agent does not know the remaining cells exist".
METHOD_FRONTIER_TRUEKNOWN = "Frontier-TrueKnown"
# A cell counts as done only when the belief and the true visit maps agree:
# mis-booked cells re-enter the target set.
METHOD_FRONTIER_LEDGER = "Frontier-LedgerRepair"

# Order used in tables and figures
METHOD_ORDER = [
    METHOD_FRONTIER,
    METHOD_FRONTIER_REVISIT,
    METHOD_FRONTIER_UTILITY,
    METHOD_FRONTIER_UA,
    METHOD_GREEDY,
    METHOD_CHAO_U,
]
