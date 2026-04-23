from __future__ import annotations

from datetime import UTC, datetime

# =============================================================================
# USER INPUTS
# Set these values before running the simulation.
# =============================================================================

# -- Orbital elements ---------------------------------------------------------
A_KM: float = 6950.0       # Semi-major axis [km]  (must be > 6378.1363)
E: float = 0.001            # Eccentricity [-]       (0 <= e < 1)
I_DEG: float = 98.0         # Inclination [deg]
RAAN_DEG: float = 245.0       # Right ascension of ascending node [deg]
ARGP_DEG: float = 0.0       # Argument of perigee [deg]
NU_DEG: float = 150.0         # True anomaly at epoch [deg]

# -- Sail / spacecraft --------------------------------------------------------
REFLECTIVITY: float = 0.9       # Optical reflectivity of sail membrane [0, 1]
DRAG_COEFFICIENT: float = 1.2   # Median Aerodynamic drag coefficient Cd [-] Face on more like 1.2
MASS_KG: float = 0.250           # Total spacecraft mass [kg]

# =============================================================================
# ESTIMATED / DEFAULT PARAMETERS
# Adjust if you have better estimates; sensible defaults are provided.
# =============================================================================

# Simulation epoch – ISO-8601 string; defaults to current UTC time at import.
EPOCH: str = datetime.now(UTC).isoformat()

# Number of evenly-spaced samples over one orbital period.
STEPS: int = 1800

# Number of consecutive orbits to simulate.
NUM_ORBITS: int = 1

# Attitude propagation mode:
# - "dynamic": integrate rotational dynamics from torques (current behavior)
# - "velocity_pointing": kinematic attitude law; selected body axis tracks velocity
# - "static_pointing": keep initial attitude fixed in inertial frame
ATTITUDE_MODE: str = "dynamic"

# Body axis to align with the instantaneous velocity vector when
# ATTITUDE_MODE == "velocity_pointing". Allowed: "x", "y", "z", "-x", "-y", "-z".
# Axis meaning in this model:
# - x / -x: sail normal axis (face normal)
# - y / -y: in-plane, non-normal axis
# - z / -z: in-plane, non-normal axis
VELOCITY_POINTING_AXIS: str = "x"

# Body axis to align with the initial instantaneous velocity vector when
# ATTITUDE_MODE is "dynamic" or "static_pointing". Allowed: "x", "y", "z", "-x", "-y", "-z".
# This is applied only once at startup.
INITIAL_POINTING_AXIS: str = "x"

# Enable simple spin stabilization around body +x when ATTITUDE_MODE == "dynamic".
# When enabled, body angular rate is constrained to [SPIN_RATE_DEG_S, 0, 0] each step.
SPIN_STABILIZE_X_AXIS: bool = False

# Target spin rate for x-axis spin stabilization [deg/s]. Used only when
# SPIN_STABILIZE_X_AXIS is True and ATTITUDE_MODE == "dynamic".
SPIN_RATE_DEG_S: float = 0.0

# Optional initial body attitude rate [deg/s] in body-frame [wx, wy, wz].
# Default uses an EarthCup-style +X spin.
INITIAL_OMEGA_BODY_DEG_S: tuple[float, float, float] = (2520.0, 0.0, 0.0)

# Optional initial deployment state in [0, 1], where 0 is stowed and 1 is fully deployed.
INITIAL_DEPLOYMENT_STATE: float = 1.0

# Optional deployment rate command [1/s]. Positive deploys toward 1, negative retracts toward 0.
DEPLOYMENT_RATE_PER_S: float = 0.0

# Optional ramp duration [s] applied to deployment rate at startup.
# Set > 0 to linearly ramp from 0 to DEPLOYMENT_RATE_PER_S over this interval.
DEPLOYMENT_RATE_RAMP_S: float = 0.0

# Optional aerodynamic coefficient table generated from ADBSat outputs.
# When enabled, coefficients are interpolated by altitude and angle of attack.
USE_ADBSAT_AERO_TABLE: bool = False
AERO_COEFF_TABLE_CSV: str = "adbsat_aero_coefficients.csv"

# Gas-surface accommodation parameters used by free-molecular coefficients.
AERO_ACCOM_THERMAL: float = 1.0
AERO_ACCOM_ENERGY: float = 1.0

# NRLMSISE-00 space-weather indices
F107: float = 150.0     # Daily F10.7 solar flux index (solar flux units)
F107A: float = 150.0    # 81-day centred average F10.7 index (solar flux units)
AP: float = 4.0         # Daily geomagnetic Ap index [-]

# Center-of-pressure offset from center-of-mass in body axes [m].
# Non-zero values produce a pressure-driven attitude torque.
CP_OFFSET_X_M: float = 0.0
CP_OFFSET_Y_M: float = 0.0
CP_OFFSET_Z_M: float = 0.1

# Optional horizon transition width applied to SRP activation, in sin(elevation) units.
# Set to 0.0 for hard on/off behavior; positive values smooth the force ramp near sunrise/sunset.
SOLAR_HORIZON_BLEND_SIN: float = 0.01

# Path for the output CSV file.
OUTPUT: str = "orbit_conditions.csv"

# Validation harness controls.
ENABLE_VALIDATION: bool = False
VALIDATION_SUMMARY_FILE: str = "validation_summary.txt"

# Plotting controls.
# If True, generate attitude and angular-rate plots at the end of each simulation run.
PLOT_RESULTS: bool = True

# If True, save the generated figures as timestamped PNG files in PLOT_OUTPUT_DIR.
PLOT_SAVE_PNG: bool = True

# If True, show plots in non-blocking mode to avoid blocking batch simulation workflows.
PLOT_SHOW_NON_BLOCKING: bool = True

# Directory used when PLOT_SAVE_PNG is enabled.
PLOT_OUTPUT_DIR: str = "plots"
