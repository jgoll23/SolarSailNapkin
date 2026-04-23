from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from math import atan2, cos, pi, sin, sqrt
from pathlib import Path
from types import SimpleNamespace

import nrlmsise00
import numpy as np
try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency at runtime
    plt = None

import parameters as params
from astropy import units as u
from astropy.coordinates import GCRS, ITRS, CartesianRepresentation, EarthLocation, get_sun
from astropy.time import Time
from astropy.utils import iers


MU_EARTH_KM3_S2 = 398600.4418
R_EARTH_KM = 6378.1363
SOLAR_CONSTANT_W_M2 = 1361.0
SPEED_OF_LIGHT_M_S = 299792458.0
EARTH_ROT_RATE_RAD_S = 7.2921159e-5

MU_EARTH_M3_S2 = MU_EARTH_KM3_S2 * 1e9

HEX_LONGEST_DIAMETER_M = 1.0
HEX_CIRCUMRADIUS_M = HEX_LONGEST_DIAMETER_M / 2.0
HEX_SIDE_M = HEX_CIRCUMRADIUS_M
HEX_AREA_M2 = (3.0 * sqrt(3.0) / 2.0) * (HEX_SIDE_M**2)

# Use bundled Earth orientation data instead of network fetches for portability.
iers.conf.auto_download = False


@dataclass(frozen=True)
class OrbitalElements:
    a_km: float
    e: float
    i_deg: float
    raan_deg: float
    argp_deg: float
    nu_deg: float


@dataclass(frozen=True)
class ActuatorSizingResult:
    """Results of actuator sizing analysis from disturbance torque history."""
    max_control_torque_nm: float
    rw_momentum_capacity_nms: float
    equivalent_cp_shift_authority_m: float


@dataclass(frozen=True)
class AeroCoefficientTable:
    alt_grid_km: np.ndarray
    aoa_grid_rad: np.ndarray
    cp_grid: np.ndarray
    cn_grid: np.ndarray
    ct_grid: np.ndarray


@dataclass(frozen=True)
class ValidationCheckResult:
    name: str
    passed: bool
    details: str
    metric: float | None = None
    threshold: float | None = None


@dataclass
class RuntimeDiagnostics:
    max_attitude_orthonormality_error: float = 0.0
    min_attitude_det: float = float("inf")
    max_attitude_det: float = float("-inf")
    nan_or_inf_events: list[str] = field(default_factory=list)
    unphysical_state_events: list[str] = field(default_factory=list)

    @property
    def has_nan_or_inf(self) -> bool:
        return len(self.nan_or_inf_events) > 0

    @property
    def has_unphysical_state(self) -> bool:
        return len(self.unphysical_state_events) > 0


def load_params() -> SimpleNamespace:
    """Load all simulation parameters from parameters.py."""
    return SimpleNamespace(
        a_km=params.A_KM,
        e=params.E,
        i_deg=params.I_DEG,
        raan_deg=params.RAAN_DEG,
        argp_deg=params.ARGP_DEG,
        nu_deg=params.NU_DEG,
        epoch=params.EPOCH,
        steps=params.STEPS,
        f107=params.F107,
        f107a=params.F107A,
        ap=params.AP,
        output=params.OUTPUT,
        reflectivity=params.REFLECTIVITY,
        drag_coefficient=params.DRAG_COEFFICIENT,
        mass_kg=params.MASS_KG,
        cp_offset_x_m=getattr(params, "CP_OFFSET_X_M", 0.0),
        cp_offset_y_m=getattr(params, "CP_OFFSET_Y_M", 0.0),
        cp_offset_z_m=params.CP_OFFSET_Z_M,
        solar_horizon_blend_sin=getattr(params, "SOLAR_HORIZON_BLEND_SIN", 0.0),
        num_orbits=params.NUM_ORBITS,
        attitude_mode=params.ATTITUDE_MODE,
        velocity_pointing_axis=params.VELOCITY_POINTING_AXIS,
        initial_pointing_axis=getattr(params, "INITIAL_POINTING_AXIS", params.VELOCITY_POINTING_AXIS),
        spin_stabilize_x_axis=params.SPIN_STABILIZE_X_AXIS,
        spin_rate_deg_s=params.SPIN_RATE_DEG_S,
        use_adbsat_aero_table=params.USE_ADBSAT_AERO_TABLE,
        aero_coeff_table_csv=params.AERO_COEFF_TABLE_CSV,
        aero_accom_thermal=params.AERO_ACCOM_THERMAL,
        aero_accom_energy=params.AERO_ACCOM_ENERGY,
        initial_omega_body_deg_s=getattr(params, "INITIAL_OMEGA_BODY_DEG_S", (30.0, 0.0, 0.0)),
        initial_deployment_state=getattr(params, "INITIAL_DEPLOYMENT_STATE", 1.0),
        deployment_rate_per_s=getattr(params, "DEPLOYMENT_RATE_PER_S", 0.0),
        deployment_rate_ramp_s=getattr(params, "DEPLOYMENT_RATE_RAMP_S", 0.0),
        enable_validation=getattr(params, "ENABLE_VALIDATION", True),
        validation_summary_file=getattr(params, "VALIDATION_SUMMARY_FILE", "validation_summary.txt"),
        plot_results=getattr(params, "PLOT_RESULTS", True),
        plot_save_png=getattr(params, "PLOT_SAVE_PNG", False),
        plot_show_non_blocking=getattr(params, "PLOT_SHOW_NON_BLOCKING", True),
        plot_output_dir=getattr(params, "PLOT_OUTPUT_DIR", "plots"),
    )


def validate_elements(elements: OrbitalElements) -> None:
    if elements.a_km <= R_EARTH_KM:
        raise ValueError("Semi-major axis must be greater than Earth radius.")
    if not (0.0 <= elements.e < 1.0):
        raise ValueError("Eccentricity must satisfy 0 <= e < 1 for elliptical orbit.")


def validate_sail_inputs(reflectivity: float, drag_coefficient: float, mass_kg: float) -> None:
    if not (0.0 <= reflectivity <= 1.0):
        raise ValueError("Reflectivity must be in [0, 1].")
    if drag_coefficient <= 0.0:
        raise ValueError("Drag coefficient must be > 0.")
    if mass_kg <= 0.0:
        raise ValueError("Mass must be > 0.")


def validate_aero_inputs(
    use_adbsat_aero_table: bool,
    aero_coeff_table_csv: str,
    accom_thermal: float,
    accom_energy: float,
) -> None:
    if not (0.0 <= accom_thermal <= 1.0):
        raise ValueError("AERO_ACCOM_THERMAL must be in [0, 1].")
    if not (0.0 <= accom_energy <= 1.0):
        raise ValueError("AERO_ACCOM_ENERGY must be in [0, 1].")
    if use_adbsat_aero_table and not Path(aero_coeff_table_csv).exists():
        raise ValueError(
            "AERO_COEFF_TABLE_CSV does not exist; generate it from ADBSat and set the correct path."
        )


def parse_axis_string(axis: str) -> np.ndarray:
    axis_map = {
        "x": np.array([1.0, 0.0, 0.0], dtype=float),
        "y": np.array([0.0, 1.0, 0.0], dtype=float),
        "z": np.array([0.0, 0.0, 1.0], dtype=float),
        "-x": np.array([-1.0, 0.0, 0.0], dtype=float),
        "-y": np.array([0.0, -1.0, 0.0], dtype=float),
        "-z": np.array([0.0, 0.0, -1.0], dtype=float),
    }
    key = axis.strip().lower()
    if key not in axis_map:
        raise ValueError('VELOCITY_POINTING_AXIS must be one of "x", "y", "z", "-x", "-y", "-z".')
    return axis_map[key]


def validate_attitude_inputs(
    attitude_mode: str,
    velocity_pointing_axis: str,
    initial_pointing_axis: str,
    spin_stabilize_x_axis: bool,
    spin_rate_deg_s: float,
) -> None:
    allowed_modes = {"dynamic", "velocity_pointing", "static_pointing"}
    mode = attitude_mode.strip().lower()
    if mode not in allowed_modes:
        raise ValueError('ATTITUDE_MODE must be one of "dynamic", "velocity_pointing", or "static_pointing".')
    parse_axis_string(velocity_pointing_axis)
    parse_axis_string(initial_pointing_axis)
    if spin_stabilize_x_axis and spin_rate_deg_s <= 0.0:
        raise ValueError("SPIN_RATE_DEG_S must be > 0 when SPIN_STABILIZE_X_AXIS is enabled.")


def orbital_period_seconds(a_km: float) -> float:
    return 2.0 * pi * sqrt((a_km**3) / MU_EARTH_KM3_S2)


def true_to_eccentric_anomaly(true_anomaly_rad: float, eccentricity: float) -> float:
    sin_nu = sin(true_anomaly_rad)
    cos_nu = cos(true_anomaly_rad)
    return atan2(sin_nu * sqrt(1.0 - eccentricity**2), eccentricity + cos_nu)


def solve_kepler_equation(mean_anomaly_rad: float, eccentricity: float) -> float:
    e_anomaly = mean_anomaly_rad
    for _ in range(40):
        f = e_anomaly - eccentricity * sin(e_anomaly) - mean_anomaly_rad
        fp = 1.0 - eccentricity * cos(e_anomaly)
        delta = f / fp
        e_anomaly -= delta
        if abs(delta) < 1e-12:
            break
    return e_anomaly


def eccentric_to_true_anomaly(e_anomaly_rad: float, eccentricity: float) -> float:
    sin_e = sin(e_anomaly_rad)
    cos_e = cos(e_anomaly_rad)
    return atan2(
        sqrt(1.0 - eccentricity**2) * sin_e,
        cos_e - eccentricity,
    )


def perifocal_position_km(a_km: float, eccentricity: float, true_anomaly_rad: float) -> np.ndarray:
    p_km = a_km * (1.0 - eccentricity**2)
    radius_km = p_km / (1.0 + eccentricity * cos(true_anomaly_rad))
    return np.array(
        [radius_km * cos(true_anomaly_rad), radius_km * sin(true_anomaly_rad), 0.0],
        dtype=float,
    )


def perifocal_velocity_km_s(a_km: float, eccentricity: float, true_anomaly_rad: float) -> np.ndarray:
    p_km = a_km * (1.0 - eccentricity**2)
    sqrt_mu_over_p = sqrt(MU_EARTH_KM3_S2 / p_km)
    return np.array(
        [
            -sqrt_mu_over_p * sin(true_anomaly_rad),
            sqrt_mu_over_p * (eccentricity + cos(true_anomaly_rad)),
            0.0,
        ],
        dtype=float,
    )


def rotation_perifocal_to_eci(raan_rad: float, inclination_rad: float, argp_rad: float) -> np.ndarray:
    c_raan = cos(raan_rad)
    s_raan = sin(raan_rad)
    c_i = cos(inclination_rad)
    s_i = sin(inclination_rad)
    c_w = cos(argp_rad)
    s_w = sin(argp_rad)

    return np.array(
        [
            [c_raan * c_w - s_raan * s_w * c_i, -c_raan * s_w - s_raan * c_w * c_i, s_raan * s_i],
            [s_raan * c_w + c_raan * s_w * c_i, -s_raan * s_w + c_raan * c_w * c_i, -c_raan * s_i],
            [s_w * s_i, c_w * s_i, c_i],
        ],
        dtype=float,
    )


def nrlmsise_conditions(
    when_utc: datetime,
    altitude_km: float,
    latitude_deg: float,
    longitude_deg: float,
    f107a: float,
    f107: float,
    ap: float,
) -> tuple[float, float, float]:
    species, temps = nrlmsise00.msise_model(
        when_utc,
        altitude_km,
        latitude_deg,
        longitude_deg,
        f107a,
        f107,
        ap,
    )
    rho_kg_m3 = species[5] * 1000.0
    exospheric_temp_k = float(temps[0])
    local_temp_k = float(temps[1])
    return rho_kg_m3, exospheric_temp_k, local_temp_k


def solar_metrics(
    sat_eci_km: np.ndarray,
    sun_eci_km: np.ndarray,
    horizon_blend_sin: float,
) -> tuple[float, bool, float, float]:
    sun_norm_km = np.linalg.norm(sun_eci_km)
    sun_dir = sun_eci_km / sun_norm_km

    proj = float(np.dot(sat_eci_km, sun_dir))
    perp = np.linalg.norm(sat_eci_km - proj * sun_dir)
    in_eclipse = (proj < 0.0) and (perp < R_EARTH_KM)

    sat_to_sun = sun_eci_km - sat_eci_km
    sat_to_sun_dir = sat_to_sun / np.linalg.norm(sat_to_sun)
    sat_zenith = sat_eci_km / np.linalg.norm(sat_eci_km)
    sun_elevation_sin = float(np.dot(sat_zenith, sat_to_sun_dir))
    sun_elevation_sin = max(-1.0, min(1.0, sun_elevation_sin))

    solar_flux = SOLAR_CONSTANT_W_M2 / ((sun_norm_km / 149597870.7) ** 2)
    if in_eclipse:
        return 0.0, in_eclipse, sun_elevation_sin, 0.0

    # Smoothly ramp solar forcing near the horizon to avoid step-like force/torque jumps.
    horizon_blend_sin = max(0.0, float(horizon_blend_sin))
    if horizon_blend_sin <= 0.0:
        horizon_factor = 1.0 if sun_elevation_sin > 0.0 else 0.0
    else:
        blend = float(np.clip(sun_elevation_sin / horizon_blend_sin, 0.0, 1.0))
        horizon_factor = blend * blend * (3.0 - 2.0 * blend)

    return solar_flux * horizon_factor, in_eclipse, sun_elevation_sin, horizon_factor


def skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )


def reorthonormalize(matrix: np.ndarray) -> np.ndarray:
    u_mat, _, v_t = np.linalg.svd(matrix)
    rot = u_mat @ v_t
    if np.linalg.det(rot) < 0.0:
        u_mat[:, -1] *= -1.0
        rot = u_mat @ v_t
    return rot


def regular_hex_vertices_yz(circumradius_m: float) -> np.ndarray:
    # Orientation puts one longest diagonal along the z-axis.
    angles = np.deg2rad([90.0, 30.0, -30.0, -90.0, -150.0, 150.0])
    y = circumradius_m * np.cos(angles)
    z = circumradius_m * np.sin(angles)
    return np.column_stack((y, z))


def polygon_area_and_planar_inertia(vertices_yz: np.ndarray) -> tuple[float, float, float, float]:
    y = vertices_yz[:, 0]
    z = vertices_yz[:, 1]
    y_next = np.roll(y, -1)
    z_next = np.roll(z, -1)

    cross = y * z_next - y_next * z
    area = 0.5 * np.sum(cross)
    if abs(area) < 1e-12:
        raise ValueError("Hexagon area collapsed during inertia computation.")

    iyy = (1.0 / 12.0) * np.sum((z**2 + z * z_next + z_next**2) * cross)
    izz = (1.0 / 12.0) * np.sum((y**2 + y * y_next + y_next**2) * cross)
    ixx = iyy + izz

    area_abs = abs(area)
    ixx = abs(ixx)
    iyy = abs(iyy)
    izz = abs(izz)
    return area_abs, ixx, iyy, izz


def sail_body_inertia_kg_m2(mass_kg: float) -> np.ndarray:
    verts = regular_hex_vertices_yz(HEX_CIRCUMRADIUS_M)
    area_m2, ixx_area, iyy_area, izz_area = polygon_area_and_planar_inertia(verts)
    area_density = mass_kg / area_m2
    return np.diag(
        [
            area_density * ixx_area,
            area_density * iyy_area,
            area_density * izz_area,
        ]
    )


def inertial_to_body(matrix_body_to_inertial: np.ndarray, vec_inertial: np.ndarray) -> np.ndarray:
    return matrix_body_to_inertial.T @ vec_inertial


def body_to_inertial(matrix_body_to_inertial: np.ndarray, vec_body: np.ndarray) -> np.ndarray:
    return matrix_body_to_inertial @ vec_body


def wrap_angle_deg(angle_deg: float) -> float:
    return float(angle_deg % 360.0)


def euler_zyx_from_c_ib_deg(c_ib: np.ndarray) -> np.ndarray:
    """Convert body-to-inertial DCM to ZYX Euler angles [roll, pitch, yaw] in degrees."""
    r20 = float(np.clip(c_ib[2, 0], -1.0, 1.0))
    pitch = -np.arcsin(r20)

    cos_pitch = np.cos(pitch)
    if abs(cos_pitch) > 1e-8:
        roll = np.arctan2(c_ib[2, 1], c_ib[2, 2])
        yaw = np.arctan2(c_ib[1, 0], c_ib[0, 0])
    else:
        # Near gimbal lock, keep yaw finite and let roll absorb heading ambiguity.
        roll = np.arctan2(-c_ib[1, 2], c_ib[1, 1])
        yaw = 0.0

    return np.rad2deg(np.array([roll, pitch, yaw], dtype=float))


def plot_attitude_and_omega_histories(
    time_s: np.ndarray,
    euler_deg_hist: np.ndarray,
    omega_body_rad_s_hist: np.ndarray,
    delta_v_axis_hist_m_s: np.ndarray,
    disturbance_torque_body_nm_hist: np.ndarray,
    show_non_blocking: bool,
    save_png: bool,
    output_dir: str,
) -> None:
    if plt is None:
        print("Plotting skipped: matplotlib is not installed. Add matplotlib to dependencies to enable plots.")
        return
    if (
        time_s.size == 0
        or euler_deg_hist.size == 0
        or omega_body_rad_s_hist.size == 0
        or delta_v_axis_hist_m_s.size == 0
        or disturbance_torque_body_nm_hist.size == 0
    ):
        print("Plotting skipped: one or more plot histories were empty.")
        return

    time_min = time_s / 60.0
    omega_deg_s_hist = np.rad2deg(omega_body_rad_s_hist)

    fig_att, ax_att = plt.subplots(figsize=(10, 5))
    ax_att.plot(time_min, euler_deg_hist[:, 0], label="Roll")
    ax_att.plot(time_min, euler_deg_hist[:, 1], label="Pitch")
    ax_att.plot(time_min, euler_deg_hist[:, 2], label="Yaw")
    ax_att.set_xlabel("Time [min]")
    ax_att.set_ylabel("Euler Angle [deg]")
    ax_att.set_title("Attitude vs Time (ZYX Euler Angles)")
    ax_att.grid(True, alpha=0.3)
    ax_att.legend()
    fig_att.tight_layout()

    fig_omega, ax_omega = plt.subplots(figsize=(10, 5))
    ax_omega.plot(time_min, omega_deg_s_hist[:, 0], label=r"$\omega_x$")
    ax_omega.plot(time_min, omega_deg_s_hist[:, 1], label=r"$\omega_y$")
    ax_omega.plot(time_min, omega_deg_s_hist[:, 2], label=r"$\omega_z$")
    ax_omega.set_xlabel("Time [min]")
    ax_omega.set_ylabel("Angular Rate [deg/s]")
    ax_omega.set_title("Angular Velocity vs Time")
    ax_omega.grid(True, alpha=0.3)
    ax_omega.legend()
    fig_omega.tight_layout()

    fig_delta_v, ax_delta_v = plt.subplots(figsize=(10, 5))
    ax_delta_v.plot(time_min, delta_v_axis_hist_m_s[:, 0], label=r"$\Delta v_x$")
    ax_delta_v.plot(time_min, delta_v_axis_hist_m_s[:, 1], label=r"$\Delta v_y$")
    ax_delta_v.plot(time_min, delta_v_axis_hist_m_s[:, 2], label=r"$\Delta v_z$")
    ax_delta_v.set_xlabel("Time [min]")
    ax_delta_v.set_ylabel("Cumulative Delta-v [m/s]")
    ax_delta_v.set_title("Delta-v vs Time (ECI Axes)")
    ax_delta_v.grid(True, alpha=0.3)
    ax_delta_v.legend()
    fig_delta_v.tight_layout()

    fig_torque, ax_torque = plt.subplots(figsize=(10, 5))
    ax_torque.plot(time_min, disturbance_torque_body_nm_hist[:, 0], label=r"$\tau_x$")
    ax_torque.plot(time_min, disturbance_torque_body_nm_hist[:, 1], label=r"$\tau_y$")
    ax_torque.plot(time_min, disturbance_torque_body_nm_hist[:, 2], label=r"$\tau_z$")
    ax_torque.set_xlabel("Time [min]")
    ax_torque.set_ylabel("Disturbance Torque [N*m]")
    ax_torque.set_title("Disturbance Torque vs Time (Body Axes)")
    ax_torque.grid(True, alpha=0.3)
    ax_torque.legend()
    fig_torque.tight_layout()

    saved_files: list[Path] = []
    if save_png:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        att_path = out_dir / f"attitude_{stamp}.png"
        omega_path = out_dir / f"angular_velocity_{stamp}.png"
        delta_v_path = out_dir / f"delta_v_axes_{stamp}.png"
        torque_path = out_dir / f"disturbance_torque_{stamp}.png"
        fig_att.savefig(att_path, dpi=150)
        fig_omega.savefig(omega_path, dpi=150)
        fig_delta_v.savefig(delta_v_path, dpi=150)
        fig_torque.savefig(torque_path, dpi=150)
        saved_files = [att_path, omega_path, delta_v_path, torque_path]

    if show_non_blocking:
        plt.show(block=False)
        plt.pause(0.001)
    else:
        plt.close(fig_att)
        plt.close(fig_omega)
        plt.close(fig_delta_v)
        plt.close(fig_torque)

    if saved_files:
        for saved_file in saved_files:
            print(f"Saved plot: {saved_file}")


def normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm < eps:
        raise ValueError("Cannot normalize near-zero vector.")
    return vec / norm


def coerce_vec3(value: object, field_name: str) -> np.ndarray:
    vec = np.asarray(value, dtype=float)
    if vec.shape != (3,):
        raise ValueError(f"{field_name} must be a length-3 iterable of numbers.")
    return vec


def _find_column_index(header: list[str], candidates: tuple[str, ...], required: bool = True) -> int | None:
    lowered = [h.strip().lower() for h in header]
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lowered:
            return lowered.index(key)
    if required:
        raise ValueError(f"Missing required column. Expected one of: {candidates}")
    return None


def _bilinear_interpolate(x_grid: np.ndarray, y_grid: np.ndarray, values: np.ndarray, x: float, y: float) -> float:
    x_clamped = float(np.clip(x, x_grid[0], x_grid[-1]))
    y_clamped = float(np.clip(y, y_grid[0], y_grid[-1]))

    ix_hi = int(np.searchsorted(x_grid, x_clamped, side="right"))
    iy_hi = int(np.searchsorted(y_grid, y_clamped, side="right"))
    ix_hi = min(max(ix_hi, 1), len(x_grid) - 1)
    iy_hi = min(max(iy_hi, 1), len(y_grid) - 1)
    ix_lo = ix_hi - 1
    iy_lo = iy_hi - 1

    x0 = float(x_grid[ix_lo])
    x1 = float(x_grid[ix_hi])
    y0 = float(y_grid[iy_lo])
    y1 = float(y_grid[iy_hi])

    q00 = float(values[ix_lo, iy_lo])
    q01 = float(values[ix_lo, iy_hi])
    q10 = float(values[ix_hi, iy_lo])
    q11 = float(values[ix_hi, iy_hi])

    tx = 0.0 if abs(x1 - x0) < 1e-12 else (x_clamped - x0) / (x1 - x0)
    ty = 0.0 if abs(y1 - y0) < 1e-12 else (y_clamped - y0) / (y1 - y0)

    q0 = q00 * (1.0 - ty) + q01 * ty
    q1 = q10 * (1.0 - ty) + q11 * ty
    return float(q0 * (1.0 - tx) + q1 * tx)


def load_aero_coefficient_table(csv_path: str) -> AeroCoefficientTable:
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError("Aerodynamic coefficient table must contain a header and at least one data row.")

    header = rows[0]
    i_alt = _find_column_index(header, ("alt_km", "altitude_km", "height_km"))
    i_aoa = _find_column_index(header, ("aoa_deg", "aoa", "angle_of_attack_deg"))
    i_cp = _find_column_index(header, ("cp", "c_p", "pressure_coefficient"))
    i_cn = _find_column_index(header, ("cn", "c_n", "normal_coefficient"))
    i_ct = _find_column_index(header, ("ct", "c_t", "tangential_coefficient"), required=False)

    records: list[tuple[float, float, float, float, float]] = []
    for row in rows[1:]:
        if not row or all(not cell.strip() for cell in row):
            continue
        alt_km = float(row[i_alt])
        aoa_deg = float(row[i_aoa])
        cp = float(row[i_cp])
        cn = float(row[i_cn])
        ct = float(row[i_ct]) if i_ct is not None else 0.0
        records.append((alt_km, np.deg2rad(aoa_deg), cp, cn, ct))

    if not records:
        raise ValueError("Aerodynamic coefficient table contains no numeric data rows.")

    alt_grid = np.array(sorted({rec[0] for rec in records}), dtype=float)
    aoa_grid = np.array(sorted({rec[1] for rec in records}), dtype=float)

    cp_grid = np.full((len(alt_grid), len(aoa_grid)), np.nan, dtype=float)
    cn_grid = np.full((len(alt_grid), len(aoa_grid)), np.nan, dtype=float)
    ct_grid = np.full((len(alt_grid), len(aoa_grid)), np.nan, dtype=float)

    alt_index = {val: idx for idx, val in enumerate(alt_grid.tolist())}
    aoa_index = {val: idx for idx, val in enumerate(aoa_grid.tolist())}

    for alt_km, aoa_rad, cp, cn, ct in records:
        i = alt_index[alt_km]
        j = aoa_index[aoa_rad]
        cp_grid[i, j] = cp
        cn_grid[i, j] = cn
        ct_grid[i, j] = ct

    if np.isnan(cp_grid).any() or np.isnan(cn_grid).any() or np.isnan(ct_grid).any():
        raise ValueError(
            "Aerodynamic coefficient table must define a complete altitude x AoA grid for interpolation."
        )

    return AeroCoefficientTable(
        alt_grid_km=alt_grid,
        aoa_grid_rad=aoa_grid,
        cp_grid=cp_grid,
        cn_grid=cn_grid,
        ct_grid=ct_grid,
    )


def velocity_pointing_attitude(r_eci_km: np.ndarray, v_eci_km_s: np.ndarray, axis_body: np.ndarray) -> np.ndarray:
    # Build desired inertial frame from along-track and orbit-normal directions.
    d1 = normalize(v_eci_km_s)
    d3 = np.cross(r_eci_km, v_eci_km_s)
    if np.linalg.norm(d3) < 1e-12:
        d3 = np.cross(d1, np.array([0.0, 0.0, 1.0], dtype=float))
    d3 = normalize(d3)
    d2 = normalize(np.cross(d3, d1))
    d3 = normalize(np.cross(d1, d2))
    d_mat = np.column_stack((d1, d2, d3))

    # Build an orthonormal body triad where b1 is the selected pointing axis.
    b1 = normalize(axis_body)
    seed = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(float(np.dot(seed, b1))) > 0.95:
        seed = np.array([0.0, 1.0, 0.0], dtype=float)
    b2 = normalize(seed - np.dot(seed, b1) * b1)
    b3 = normalize(np.cross(b1, b2))
    b2 = normalize(np.cross(b3, b1))
    b_mat = np.column_stack((b1, b2, b3))

    return d_mat @ b_mat.T


def elements_from_state(r_eci_km: np.ndarray, v_eci_km_s: np.ndarray) -> OrbitalElements:
    mu = MU_EARTH_KM3_S2
    r_norm = np.linalg.norm(r_eci_km)
    v_norm = np.linalg.norm(v_eci_km_s)
    if r_norm < 1e-12:
        raise ValueError("State conversion failed: position norm is too small.")

    h_vec = np.cross(r_eci_km, v_eci_km_s)
    h_norm = np.linalg.norm(h_vec)
    if h_norm < 1e-12:
        raise ValueError("State conversion failed: angular momentum norm is too small.")

    k_hat = np.array([0.0, 0.0, 1.0], dtype=float)
    n_vec = np.cross(k_hat, h_vec)
    n_norm = np.linalg.norm(n_vec)

    e_vec = np.cross(v_eci_km_s, h_vec) / mu - r_eci_km / r_norm
    ecc = float(np.linalg.norm(e_vec))

    specific_energy = 0.5 * v_norm**2 - mu / r_norm
    if abs(specific_energy) < 1e-12:
        raise ValueError("State conversion failed: specific orbital energy is near zero.")
    a_km = -mu / (2.0 * specific_energy)

    incl = float(np.degrees(np.arccos(np.clip(h_vec[2] / h_norm, -1.0, 1.0))))

    if n_norm > 1e-12:
        raan = wrap_angle_deg(float(np.degrees(atan2(n_vec[1], n_vec[0]))))
    else:
        raan = 0.0

    if ecc > 1e-10 and n_norm > 1e-12:
        argp = wrap_angle_deg(
            float(
                np.degrees(
                    atan2(
                        np.dot(np.cross(n_vec, e_vec), h_vec) / (n_norm * h_norm * ecc),
                        np.dot(n_vec, e_vec) / (n_norm * ecc),
                    )
                )
            )
        )
    elif ecc > 1e-10:
        argp = wrap_angle_deg(float(np.degrees(atan2(e_vec[1], e_vec[0]))))
    else:
        argp = 0.0

    if ecc > 1e-10:
        true_anom = wrap_angle_deg(
            float(
                np.degrees(
                    atan2(
                        np.dot(np.cross(e_vec, r_eci_km), h_vec) / (ecc * h_norm * r_norm),
                        np.dot(e_vec, r_eci_km) / (ecc * r_norm),
                    )
                )
            )
        )
    elif n_norm > 1e-12:
        true_anom = wrap_angle_deg(
            float(
                np.degrees(
                    atan2(
                        np.dot(np.cross(n_vec, r_eci_km), h_vec) / (n_norm * h_norm * r_norm),
                        np.dot(n_vec, r_eci_km) / (n_norm * r_norm),
                    )
                )
            )
        )
    else:
        true_anom = wrap_angle_deg(float(np.degrees(atan2(r_eci_km[1], r_eci_km[0]))))

    return OrbitalElements(
        a_km=float(a_km),
        e=ecc,
        i_deg=incl,
        raan_deg=raan,
        argp_deg=argp,
        nu_deg=true_anom,
    )


def actuator_sizing_from_disturbances(
    torque_history_nm: list[np.ndarray], dt_s: float, inertia_body: np.ndarray, mass_kg: float
) -> ActuatorSizingResult:
    """Compute actuator-sizing requirements from disturbance torque history.
    
    Args:
        torque_history_nm: List of total disturbance torque vectors [N·m] in body frame.
        dt_s: Integration time step [seconds].
        inertia_body: Spacecraft inertia tensor [kg·m²].
        mass_kg: Spacecraft mass [kg].
    
    Returns:
        ActuatorSizingResult with control-torque requirements and authority estimates.
    """
    if not torque_history_nm or len(torque_history_nm) < 2:
        return ActuatorSizingResult(
            max_control_torque_nm=0.0,
            rw_momentum_capacity_nms=0.0,
            equivalent_cp_shift_authority_m=0.0,
        )
    
    # Maximum disturbance torque magnitude (required control authority)
    max_torque = max(np.linalg.norm(tau) for tau in torque_history_nm)
    
    # Integrated momentum requirement: sum of |torque| * dt
    total_momentum_nms = sum(np.linalg.norm(tau) for tau in torque_history_nm) * dt_s
    
    # Equivalent center-of-pressure shift needed to generate max control torque.
    # Assume worst-case force = 0.5 * SOLAR_CONSTANT * area (maximum solar pressure on sail).
    max_estimated_force_n = 0.5 * SOLAR_CONSTANT_W_M2 * HEX_AREA_M2 / SPEED_OF_LIGHT_M_S * 2.0
    
    # For torque = cross(r_offset, force), |torque| ≈ |r_offset| * |force|
    # So r_offset ≈ max_torque / max_force
    equivalent_cp_offset_m = max_torque / max(max_estimated_force_n, 1e-6)
    
    return ActuatorSizingResult(
        max_control_torque_nm=max_torque,
        rw_momentum_capacity_nms=total_momentum_nms,
        equivalent_cp_shift_authority_m=equivalent_cp_offset_m,
    )


def free_molecular_aero_coefficients(
    alt_km: float,
    angle_of_attack_rad: float,
    accom_thermal: float = 1.0,
    accom_energy: float = 1.0,
    aero_coeff_table: AeroCoefficientTable | None = None,
) -> tuple[float, float, float]:
    """Compute free-molecular-flow aerodynamic coefficients.
    
    Free molecular flow dominates at orbital altitudes where Knudsen number >> 1.
    This model computes pressure and normal-force coefficients based on angle of attack.
    
    Args:
        alt_km: Altitude [km].
        angle_of_attack_rad: Angle between sail normal and negative flow velocity [-] [rad].
        accom_thermal: Thermal accommodation coefficient [0, 1]; default = 1.0 (complete).
        accom_energy: Energy accommodation coefficient [0, 1]; default = 1.0 (complete).
    
    Returns:
        (cp, cn, ct): Pressure, normal-force, and tangential-force coefficients [-].
    """
    accom_thermal = float(np.clip(accom_thermal, 0.0, 1.0))
    accom_energy = float(np.clip(accom_energy, 0.0, 1.0))

    # Clamp angle of attack to [0, pi/2] for physical meaning
    aoa = float(np.clip(angle_of_attack_rad, 0.0, pi / 2.0))

    if aero_coeff_table is not None:
        cp = _bilinear_interpolate(
            aero_coeff_table.alt_grid_km,
            aero_coeff_table.aoa_grid_rad,
            aero_coeff_table.cp_grid,
            alt_km,
            aoa,
        )
        cn = _bilinear_interpolate(
            aero_coeff_table.alt_grid_km,
            aero_coeff_table.aoa_grid_rad,
            aero_coeff_table.cn_grid,
            alt_km,
            aoa,
        )
        ct = _bilinear_interpolate(
            aero_coeff_table.alt_grid_km,
            aero_coeff_table.aoa_grid_rad,
            aero_coeff_table.ct_grid,
            alt_km,
            aoa,
        )
        cp *= accom_thermal
        cn *= accom_thermal
        ct *= accom_energy
        return float(cp), float(cn), float(ct)

    cos_aoa = np.cos(aoa)
    sin_aoa = np.sin(aoa)
    
    # Base pressure coefficient from free molecular flow theory.
    # Depends on accommodation and angle of attack.
    # At AoA=0 (head-on), peak pressure coefficient.
    # At AoA=pi/2 (tangential), minimal coefficient.
    # Simplified model: Cp_base accounts for thermal accommodation.
    # Note: gamma(3.0) ≈ 2.0 for the free molecular flow constant
    cp_base = (2.0 / 2.0) * accom_thermal * (1.0 + cos_aoa)
    
    # Altitude scaling: at higher altitudes, free molecular effects become more pronounced.
    # This is a simplified correction factor.
    # Above ~100 km, free molecular effects dominate for typical spacecraft.
    if alt_km > 100.0:
        altitude_factor = 1.0
    elif alt_km > 60.0:
        # Transition region: scale linearly from continuum to free molecular
        altitude_factor = (alt_km - 60.0) / 40.0
    else:
        # Below ~60 km, continuum aerodynamics may be more relevant
        altitude_factor = 0.1
    
    cp = cp_base * altitude_factor
    
    # Normal force coefficient: force component perpendicular to surface in flow direction.
    # In free molecular flow, proportional to the projected area factor cos(AoA).
    cn = cp * cos_aoa
    ct = 0.15 * cp * sin_aoa * accom_energy

    return float(cp), float(cn), float(ct)


def specific_orbital_energy_km2_s2(r_eci_km: np.ndarray, v_eci_km_s: np.ndarray) -> float:
    return float(0.5 * np.dot(v_eci_km_s, v_eci_km_s) - MU_EARTH_KM3_S2 / np.linalg.norm(r_eci_km))


def specific_angular_momentum_km2_s(r_eci_km: np.ndarray, v_eci_km_s: np.ndarray) -> float:
    return float(np.linalg.norm(np.cross(r_eci_km, v_eci_km_s)))


def two_body_step_symplectic_euler(
    r_eci_km: np.ndarray,
    v_eci_km_s: np.ndarray,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    r_norm = np.linalg.norm(r_eci_km)
    gravity_km_s2 = -MU_EARTH_KM3_S2 * r_eci_km / (r_norm**3)
    v_next = v_eci_km_s + gravity_km_s2 * dt_s
    r_next = r_eci_km + v_next * dt_s
    return r_next, v_next


def kepler_state_at_time(elements: OrbitalElements, delta_t_s: float) -> tuple[np.ndarray, np.ndarray]:
    i_rad = np.deg2rad(elements.i_deg)
    raan_rad = np.deg2rad(elements.raan_deg)
    argp_rad = np.deg2rad(elements.argp_deg)
    nu0_rad = np.deg2rad(elements.nu_deg)

    e0 = true_to_eccentric_anomaly(nu0_rad, elements.e)
    m0 = e0 - elements.e * sin(e0)
    mean_motion = sqrt(MU_EARTH_KM3_S2 / (elements.a_km**3))
    m_t = m0 + mean_motion * delta_t_s
    e_t = solve_kepler_equation(m_t, elements.e)
    nu_t = eccentric_to_true_anomaly(e_t, elements.e)
    transform = rotation_perifocal_to_eci(raan_rad, i_rad, argp_rad)
    r_eci_km = transform @ perifocal_position_km(elements.a_km, elements.e, nu_t)
    v_eci_km_s = transform @ perifocal_velocity_km_s(elements.a_km, elements.e, nu_t)
    return r_eci_km, v_eci_km_s


def validate_two_body_conservation(elements: OrbitalElements) -> list[ValidationCheckResult]:
    period_s = orbital_period_seconds(elements.a_km)
    steps_per_orbit = 2000
    dt_s = period_s / steps_per_orbit
    total_steps = steps_per_orbit * 2

    i_rad = np.deg2rad(elements.i_deg)
    raan_rad = np.deg2rad(elements.raan_deg)
    argp_rad = np.deg2rad(elements.argp_deg)
    nu0_rad = np.deg2rad(elements.nu_deg)
    transform = rotation_perifocal_to_eci(raan_rad, i_rad, argp_rad)

    r_eci_km = transform @ perifocal_position_km(elements.a_km, elements.e, nu0_rad)
    v_eci_km_s = transform @ perifocal_velocity_km_s(elements.a_km, elements.e, nu0_rad)

    e0 = specific_orbital_energy_km2_s2(r_eci_km, v_eci_km_s)
    h0 = specific_angular_momentum_km2_s(r_eci_km, v_eci_km_s)
    max_rel_energy_drift = 0.0
    max_rel_h_drift = 0.0

    for _ in range(total_steps):
        r_eci_km, v_eci_km_s = two_body_step_symplectic_euler(r_eci_km, v_eci_km_s, dt_s)
        e_now = specific_orbital_energy_km2_s2(r_eci_km, v_eci_km_s)
        h_now = specific_angular_momentum_km2_s(r_eci_km, v_eci_km_s)
        max_rel_energy_drift = max(max_rel_energy_drift, abs((e_now - e0) / e0))
        max_rel_h_drift = max(max_rel_h_drift, abs((h_now - h0) / h0))

    energy_tol = 3.0e-3
    h_tol = 3.0e-3
    return [
        ValidationCheckResult(
            name="Two-body orbital energy conservation",
            passed=max_rel_energy_drift <= energy_tol,
            details=f"max relative drift={max_rel_energy_drift:.3e}",
            metric=max_rel_energy_drift,
            threshold=energy_tol,
        ),
        ValidationCheckResult(
            name="Two-body angular momentum conservation",
            passed=max_rel_h_drift <= h_tol,
            details=f"max relative drift={max_rel_h_drift:.3e}",
            metric=max_rel_h_drift,
            threshold=h_tol,
        ),
    ]


def validate_analytic_benchmarks() -> list[ValidationCheckResult]:
    circular_case = OrbitalElements(
        a_km=7000.0,
        e=0.0,
        i_deg=0.0,
        raan_deg=0.0,
        argp_deg=0.0,
        nu_deg=35.0,
    )
    circular_period_s = orbital_period_seconds(circular_case.a_km)
    circular_steps = 1200
    circular_dt = circular_period_s / circular_steps
    r_num, v_num = kepler_state_at_time(circular_case, 0.0)
    for _ in range(circular_steps):
        r_num, v_num = two_body_step_symplectic_euler(r_num, v_num, circular_dt)
    r_ref, v_ref = kepler_state_at_time(circular_case, circular_period_s)

    circular_r_error = float(np.linalg.norm(r_num - r_ref))
    circular_v_error = float(np.linalg.norm(v_num - v_ref))

    elliptical_case = OrbitalElements(
        a_km=7200.0,
        e=0.12,
        i_deg=35.0,
        raan_deg=40.0,
        argp_deg=15.0,
        nu_deg=10.0,
    )
    t_test = 0.35 * orbital_period_seconds(elliptical_case.a_km)
    elliptical_steps = 1400
    elliptical_dt = t_test / elliptical_steps
    r_num, v_num = kepler_state_at_time(elliptical_case, 0.0)
    for _ in range(elliptical_steps):
        r_num, v_num = two_body_step_symplectic_euler(r_num, v_num, elliptical_dt)
    r_ref, v_ref = kepler_state_at_time(elliptical_case, t_test)

    elliptical_r_error = float(np.linalg.norm(r_num - r_ref))
    elliptical_v_error = float(np.linalg.norm(v_num - v_ref))

    return [
        ValidationCheckResult(
            name="Analytic benchmark: circular one-period closure",
            passed=(circular_r_error <= 120.0 and circular_v_error <= 0.15),
            details=f"position error={circular_r_error:.3f} km, velocity error={circular_v_error:.3e} km/s",
        ),
        ValidationCheckResult(
            name="Analytic benchmark: elliptical state match",
            passed=(elliptical_r_error <= 120.0 and elliptical_v_error <= 0.15),
            details=f"position error={elliptical_r_error:.3f} km, velocity error={elliptical_v_error:.3e} km/s",
        ),
    ]


def validate_step_size_convergence() -> ValidationCheckResult:
    case = OrbitalElements(
        a_km=7050.0,
        e=0.03,
        i_deg=25.0,
        raan_deg=20.0,
        argp_deg=50.0,
        nu_deg=5.0,
    )
    t_final_s = 0.4 * orbital_period_seconds(case.a_km)
    step_counts = [100, 200, 400]
    errors_km: list[float] = []

    for n_steps in step_counts:
        dt_s = t_final_s / n_steps
        r_num, v_num = kepler_state_at_time(case, 0.0)
        for _ in range(n_steps):
            r_num, v_num = two_body_step_symplectic_euler(r_num, v_num, dt_s)
        r_ref, _ = kepler_state_at_time(case, t_final_s)
        errors_km.append(float(np.linalg.norm(r_num - r_ref)))

    monotonic = errors_km[0] > errors_km[1] > errors_km[2]
    order12 = np.log(errors_km[0] / errors_km[1]) / np.log(2.0) if errors_km[1] > 0.0 else np.inf
    order23 = np.log(errors_km[1] / errors_km[2]) / np.log(2.0) if errors_km[2] > 0.0 else np.inf
    observed_order = min(order12, order23)
    passed = monotonic and observed_order >= 0.7

    details = (
        f"errors_km=[{errors_km[0]:.3f}, {errors_km[1]:.3f}, {errors_km[2]:.3f}], "
        f"observed_order={observed_order:.3f}"
    )
    return ValidationCheckResult(
        name="Step-size convergence (two-body)",
        passed=passed,
        details=details,
        metric=float(observed_order),
        threshold=0.7,
    )


def validate_zero_torque_rigid_body_behavior(inertia_body: np.ndarray) -> ValidationCheckResult:
    inertia_inv = np.linalg.inv(inertia_body)
    omega0 = np.array([0.7, 0.0, 0.0], dtype=float)
    omega = omega0.copy()
    c_ib = np.eye(3, dtype=float)
    dt_s = 0.02
    total_steps = 5000

    max_omega_deviation = 0.0
    max_orth_error = 0.0
    max_det_error = 0.0

    def _zero_torque_deriv(
        w: np.ndarray, c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        w_dot = inertia_inv @ (-np.cross(w, inertia_body @ w))
        c_dot_ = c @ skew(w)
        return w_dot, c_dot_

    for _ in range(total_steps):
        k1_w, k1_c = _zero_torque_deriv(omega, c_ib)
        k2_w, k2_c = _zero_torque_deriv(omega + 0.5 * dt_s * k1_w, c_ib + 0.5 * dt_s * k1_c)
        k3_w, k3_c = _zero_torque_deriv(omega + 0.5 * dt_s * k2_w, c_ib + 0.5 * dt_s * k2_c)
        k4_w, k4_c = _zero_torque_deriv(omega + dt_s * k3_w, c_ib + dt_s * k3_c)
        omega = omega + (dt_s / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        c_ib = reorthonormalize(c_ib + (dt_s / 6.0) * (k1_c + 2.0 * k2_c + 2.0 * k3_c + k4_c))

        max_omega_deviation = max(max_omega_deviation, float(np.linalg.norm(omega - omega0)))
        orth_error = float(np.linalg.norm(c_ib.T @ c_ib - np.eye(3)))
        det_error = abs(float(np.linalg.det(c_ib)) - 1.0)
        max_orth_error = max(max_orth_error, orth_error)
        max_det_error = max(max_det_error, det_error)

    tol_omega = 1.0e-8
    tol_orth = 1.0e-9
    tol_det = 1.0e-9
    passed = max_omega_deviation <= tol_omega and max_orth_error <= tol_orth and max_det_error <= tol_det
    return ValidationCheckResult(
        name="Zero-torque rigid-body behavior",
        passed=passed,
        details=(
            f"max |omega-omega0|={max_omega_deviation:.3e} rad/s, "
            f"max orth error={max_orth_error:.3e}, max |det-1|={max_det_error:.3e}"
        ),
    )


def validate_srp_zero_in_eclipse() -> ValidationCheckResult:
    sun_eci_km = np.array([149597870.7, 0.0, 0.0], dtype=float)
    sat_eci_km = np.array([-(R_EARTH_KM + 500.0), 0.0, 0.0], dtype=float)
    sail_normal_eci = np.array([1.0, 0.0, 0.0], dtype=float)

    solar_flux, in_eclipse, _, _ = solar_metrics(sat_eci_km, sun_eci_km, horizon_blend_sin=0.0)
    sat_to_sun_m = (sun_eci_km - sat_eci_km) * 1000.0
    sun_dir = sat_to_sun_m / np.linalg.norm(sat_to_sun_m)
    incidence = max(0.0, float(np.dot(sail_normal_eci, sun_dir)))
    if solar_flux > 0.0 and incidence > 0.0:
        solar_pressure = solar_flux / SPEED_OF_LIGHT_M_S
        solar_force_mag = solar_pressure * HEX_AREA_M2 * 2.0 * (incidence**2)
        solar_force_n = -solar_force_mag * sail_normal_eci
    else:
        solar_force_n = np.zeros(3, dtype=float)

    force_norm = float(np.linalg.norm(solar_force_n))
    passed = in_eclipse and abs(solar_flux) <= 1e-12 and force_norm <= 1e-12
    return ValidationCheckResult(
        name="SRP is zero in eclipse",
        passed=passed,
        details=f"in_eclipse={in_eclipse}, solar_flux={solar_flux:.3e} W/m^2, |F_srp|={force_norm:.3e} N",
    )


def monitor_runtime_state(
    diagnostics: RuntimeDiagnostics,
    step_index: int,
    r_eci_km: np.ndarray,
    v_eci_km_s: np.ndarray,
    c_ib: np.ndarray,
    omega_body: np.ndarray,
    deployment_state: float,
    altitude_km: float,
) -> None:
    orth_error = float(np.linalg.norm(c_ib.T @ c_ib - np.eye(3)))
    det = float(np.linalg.det(c_ib))
    diagnostics.max_attitude_orthonormality_error = max(diagnostics.max_attitude_orthonormality_error, orth_error)
    diagnostics.min_attitude_det = min(diagnostics.min_attitude_det, det)
    diagnostics.max_attitude_det = max(diagnostics.max_attitude_det, det)

    finite_values = [
        np.all(np.isfinite(r_eci_km)),
        np.all(np.isfinite(v_eci_km_s)),
        np.all(np.isfinite(c_ib)),
        np.all(np.isfinite(omega_body)),
        np.isfinite(deployment_state),
        np.isfinite(altitude_km),
    ]
    if not all(finite_values):
        diagnostics.nan_or_inf_events.append(f"step={step_index}: non-finite value detected")

    radius_km = float(np.linalg.norm(r_eci_km))
    if radius_km <= R_EARTH_KM - 1.0:
        diagnostics.unphysical_state_events.append(
            f"step={step_index}: radius below Earth surface ({radius_km:.3f} km)"
        )
    if altitude_km < -1.0:
        diagnostics.unphysical_state_events.append(
            f"step={step_index}: negative altitude ({altitude_km:.3f} km)"
        )
    if not (-1e-9 <= deployment_state <= 1.0 + 1e-9):
        diagnostics.unphysical_state_events.append(
            f"step={step_index}: deployment state out of range ({deployment_state:.6f})"
        )


def runtime_diagnostics_checks(diagnostics: RuntimeDiagnostics) -> list[ValidationCheckResult]:
    det_low = diagnostics.min_attitude_det if diagnostics.min_attitude_det != float("inf") else np.nan
    det_high = diagnostics.max_attitude_det if diagnostics.max_attitude_det != float("-inf") else np.nan
    return [
        ValidationCheckResult(
            name="Attitude matrix orthonormality",
            passed=diagnostics.max_attitude_orthonormality_error <= 1e-8,
            details=f"max ||C^T C - I||_F = {diagnostics.max_attitude_orthonormality_error:.3e}",
            metric=diagnostics.max_attitude_orthonormality_error,
            threshold=1e-8,
        ),
        ValidationCheckResult(
            name="Attitude matrix determinant",
            passed=(
                np.isfinite(det_low)
                and np.isfinite(det_high)
                and abs(det_low - 1.0) <= 1e-8
                and abs(det_high - 1.0) <= 1e-8
            ),
            details=f"det(C) range=[{det_low:.9f}, {det_high:.9f}]",
        ),
        ValidationCheckResult(
            name="NaN/Inf detection",
            passed=not diagnostics.has_nan_or_inf,
            details=(
                "none detected"
                if not diagnostics.has_nan_or_inf
                else "; ".join(diagnostics.nan_or_inf_events[:5])
            ),
        ),
        ValidationCheckResult(
            name="Unphysical state detection",
            passed=not diagnostics.has_unphysical_state,
            details=(
                "none detected"
                if not diagnostics.has_unphysical_state
                else "; ".join(diagnostics.unphysical_state_events[:5])
            ),
        ),
    ]


def run_validation_harness(initial_elements: OrbitalElements, inertia_body: np.ndarray, diagnostics: RuntimeDiagnostics) -> list[ValidationCheckResult]:
    checks: list[ValidationCheckResult] = []
    checks.extend(validate_two_body_conservation(initial_elements))
    checks.extend(validate_analytic_benchmarks())
    checks.append(validate_step_size_convergence())
    checks.append(validate_zero_torque_rigid_body_behavior(inertia_body))
    checks.append(validate_srp_zero_in_eclipse())
    checks.extend(runtime_diagnostics_checks(diagnostics))
    return checks


def write_validation_summary(summary_path: str, checks: list[ValidationCheckResult]) -> tuple[int, int]:
    passed_count = sum(1 for check in checks if check.passed)
    failed_count = len(checks) - passed_count
    overall = "PASS" if failed_count == 0 else "FAIL"

    lines = [
        "Solar Sail Simulation Validation Summary",
        f"Generated: {datetime.now(UTC).isoformat()}",
        f"Overall result: {overall}",
        f"Checks passed: {passed_count}/{len(checks)}",
        "",
        "Detailed checks:",
    ]

    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        detail_line = f"- [{status}] {check.name}: {check.details}"
        if check.metric is not None and check.threshold is not None:
            detail_line += f" (metric={check.metric:.3e}, threshold={check.threshold:.3e})"
        lines.append(detail_line)

    summary_text = "\n".join(lines) + "\n"
    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(summary_text, encoding="utf-8")
    return passed_count, failed_count


def main() -> None:
    args = load_params()
    initial_elements = OrbitalElements(
        a_km=args.a_km,
        e=args.e,
        i_deg=args.i_deg,
        raan_deg=args.raan_deg,
        argp_deg=args.argp_deg,
        nu_deg=args.nu_deg,
    )
    validate_elements(initial_elements)
    validate_sail_inputs(args.reflectivity, args.drag_coefficient, args.mass_kg)
    validate_aero_inputs(
        args.use_adbsat_aero_table,
        args.aero_coeff_table_csv,
        args.aero_accom_thermal,
        args.aero_accom_energy,
    )
    validate_attitude_inputs(
        args.attitude_mode,
        args.velocity_pointing_axis,
        args.initial_pointing_axis,
        args.spin_stabilize_x_axis,
        args.spin_rate_deg_s,
    )
    if args.num_orbits < 1:
        raise ValueError("NUM_ORBITS must be at least 1.")

    attitude_mode = args.attitude_mode.strip().lower()
    velocity_pointing_axis_body = parse_axis_string(args.velocity_pointing_axis)
    initial_pointing_axis_body = parse_axis_string(args.initial_pointing_axis)
    spin_stabilize_x_axis = bool(args.spin_stabilize_x_axis)
    spin_rate_rad_s = float(np.deg2rad(args.spin_rate_deg_s))
    initial_omega_body_deg_s = coerce_vec3(args.initial_omega_body_deg_s, "INITIAL_OMEGA_BODY_DEG_S")
    initial_omega_body_rad_s = np.deg2rad(initial_omega_body_deg_s)
    initial_deployment_state = float(np.clip(args.initial_deployment_state, 0.0, 1.0))
    deployment_rate_target_per_s = float(args.deployment_rate_per_s)
    deployment_rate_ramp_s = max(0.0, float(args.deployment_rate_ramp_s))
    aero_coeff_table = (
        load_aero_coefficient_table(args.aero_coeff_table_csv) if args.use_adbsat_aero_table else None
    )

    epoch = datetime.fromisoformat(args.epoch.replace("Z", "+00:00")).astimezone(UTC)
    period_s = orbital_period_seconds(initial_elements.a_km)

    steps_per_orbit = max(2, args.steps)
    num_orbits = int(args.num_orbits)
    total_steps = num_orbits * (steps_per_orbit - 1) + 1
    dt_s = period_s / (steps_per_orbit - 1)

    i_rad = np.deg2rad(initial_elements.i_deg)
    raan_rad = np.deg2rad(initial_elements.raan_deg)
    argp_rad = np.deg2rad(initial_elements.argp_deg)
    nu0_rad = np.deg2rad(initial_elements.nu_deg)

    transform = rotation_perifocal_to_eci(raan_rad, i_rad, argp_rad)

    r_eci_km = transform @ perifocal_position_km(initial_elements.a_km, initial_elements.e, nu0_rad)
    v_eci_km_s = transform @ perifocal_velocity_km_s(initial_elements.a_km, initial_elements.e, nu0_rad)

    times_utc = [epoch + timedelta(seconds=k * dt_s) for k in range(total_steps)]

    fieldnames = [
        "time_utc",
        "orbit_index",
        "step_in_orbit",
        "x_eci_km",
        "y_eci_km",
        "z_eci_km",
        "latitude_deg",
        "longitude_deg",
        "altitude_km",
        "atmos_density_kg_m3",
        "exospheric_temp_k",
        "local_temp_k",
        "solar_flux_w_m2",
        "sunlit",
        "sun_elevation_sin",
        "solar_horizon_factor",
        "force_total_n",
        "force_drag_n",
        "force_solar_n",
        "torque_x_nm",
        "torque_y_nm",
        "torque_z_nm",
        "deployment_state",
        "effective_sail_area_m2",
        "initial_omega_x_deg_s",
        "initial_omega_y_deg_s",
        "initial_omega_z_deg_s",
        "initial_deployment_state",
        "deployment_rate_per_s",
        "deployment_rate_ramp_s",
        "a_km",
        "e",
        "i_deg",
        "raan_deg",
        "argp_deg",
        "nu_deg",
    ]

    inertia_body = sail_body_inertia_kg_m2(args.mass_kg)
    inertia_inv = np.linalg.inv(inertia_body)
    omega_body = initial_omega_body_rad_s.astype(float).copy()
    deployment_state = initial_deployment_state

    c_ib = velocity_pointing_attitude(r_eci_km, v_eci_km_s, initial_pointing_axis_body)
    if attitude_mode == "velocity_pointing":
        c_ib = velocity_pointing_attitude(r_eci_km, v_eci_km_s, velocity_pointing_axis_body)

    omega_earth_eci = np.array([0.0, 0.0, EARTH_ROT_RATE_RAD_S], dtype=float)
    cp_offset_body_m = np.array(
        [args.cp_offset_x_m, args.cp_offset_y_m, args.cp_offset_z_m],
        dtype=float,
    )

    delta_v_total_m_s = 0.0
    delta_v_drag_m_s = 0.0
    delta_v_solar_m_s = 0.0
    delta_v_axis_m_s = np.zeros(3, dtype=float)
    torque_integral_nms = np.zeros(3, dtype=float)
    torque_history_nm: list[np.ndarray] = []
    sim_time_history_s: list[float] = []
    euler_history_deg: list[np.ndarray] = []
    omega_history_rad_s: list[np.ndarray] = []
    delta_v_axis_history_m_s: list[np.ndarray] = []
    max_force_n = -np.inf
    min_force_n = np.inf
    runtime_diagnostics = RuntimeDiagnostics()

    with open(args.output, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for k, when in enumerate(times_utc):
            orbit_index = k // (steps_per_orbit - 1) if k > 0 else 0
            step_in_orbit = k % (steps_per_orbit - 1) if k > 0 else 0

            astro_time = Time(when)
            sat_gcrs = GCRS(
                CartesianRepresentation(
                    x=r_eci_km[0] * u.km,
                    y=r_eci_km[1] * u.km,
                    z=r_eci_km[2] * u.km,
                ),
                obstime=astro_time,
            )
            sat_itrs = sat_gcrs.transform_to(ITRS(obstime=astro_time))

            ecef_x = sat_itrs.cartesian.x.to_value(u.m)
            ecef_y = sat_itrs.cartesian.y.to_value(u.m)
            ecef_z = sat_itrs.cartesian.z.to_value(u.m)
            geodetic = EarthLocation.from_geocentric(ecef_x * u.m, ecef_y * u.m, ecef_z * u.m).geodetic
            lat_deg = float(geodetic.lat.deg)
            lon_deg = float(geodetic.lon.deg)
            alt_km = float(geodetic.height.to_value(u.km))

            sun_gcrs = get_sun(astro_time).transform_to(GCRS(obstime=astro_time))
            sun_eci_km = np.array(
                [
                    sun_gcrs.cartesian.x.to_value(u.km),
                    sun_gcrs.cartesian.y.to_value(u.km),
                    sun_gcrs.cartesian.z.to_value(u.km),
                ],
                dtype=float,
            )

            rho_kg_m3, texo_k, tlocal_k = nrlmsise_conditions(
                when,
                alt_km,
                lat_deg,
                lon_deg,
                args.f107a,
                args.f107,
                args.ap,
            )
            solar_flux, in_eclipse, sun_elev_sin, solar_horizon_factor = solar_metrics(
                r_eci_km,
                sun_eci_km,
                args.solar_horizon_blend_sin,
            )

            r_eci_m = r_eci_km * 1000.0
            v_eci_m_s = v_eci_km_s * 1000.0
            r_norm_m = np.linalg.norm(r_eci_m)

            if attitude_mode == "velocity_pointing":
                c_ib = velocity_pointing_attitude(r_eci_km, v_eci_km_s, velocity_pointing_axis_body)
                omega_body = np.zeros(3, dtype=float)

            elapsed_s = k * dt_s
            if deployment_rate_ramp_s > 0.0:
                ramp_alpha = min(elapsed_s / deployment_rate_ramp_s, 1.0)
                deployment_rate_per_s = deployment_rate_target_per_s * ramp_alpha
            else:
                deployment_rate_per_s = deployment_rate_target_per_s
            effective_sail_area_m2 = HEX_AREA_M2 * deployment_state

            sail_normal_eci = body_to_inertial(c_ib, np.array([1.0, 0.0, 0.0], dtype=float))

            v_atm_eci_m_s = np.cross(omega_earth_eci, r_eci_m)
            v_rel_m_s = v_eci_m_s - v_atm_eci_m_s
            v_rel_norm = np.linalg.norm(v_rel_m_s)
            if v_rel_norm > 1e-9:
                v_rel_hat = v_rel_m_s / v_rel_norm
                # Compute angle of attack between sail normal and incoming flow direction
                dot_prod = float(np.dot(sail_normal_eci, -v_rel_hat))
                dot_prod = np.clip(dot_prod, -1.0, 1.0)
                angle_of_attack_rad = float(np.arccos(dot_prod))
                # Get free-molecular aerodynamic coefficients
                cp, cn, ct = free_molecular_aero_coefficients(
                    alt_km,
                    angle_of_attack_rad,
                    accom_thermal=args.aero_accom_thermal,
                    accom_energy=args.aero_accom_energy,
                    aero_coeff_table=aero_coeff_table,
                )

                incoming_flow_dir = -v_rel_hat
                tangent_vec = incoming_flow_dir - float(np.dot(incoming_flow_dir, sail_normal_eci)) * sail_normal_eci
                tangent_norm = np.linalg.norm(tangent_vec)
                if tangent_norm > 1e-12:
                    tangent_hat = tangent_vec / tangent_norm
                else:
                    tangent_hat = np.zeros(3, dtype=float)

                aero_normal_force_n = (
                    0.5
                    * rho_kg_m3
                    * v_rel_norm**2
                    * effective_sail_area_m2
                    * cn
                    * sail_normal_eci
                )
                aero_tangential_force_n = (
                    0.5
                    * rho_kg_m3
                    * v_rel_norm**2
                    * effective_sail_area_m2
                    * ct
                    * tangent_hat
                )
                drag_force_n = args.drag_coefficient * (aero_normal_force_n + aero_tangential_force_n)
            else:
                drag_force_n = np.zeros(3, dtype=float)

            sat_to_sun_m = (sun_eci_km - r_eci_km) * 1000.0
            sat_to_sun_norm = np.linalg.norm(sat_to_sun_m)
            if sat_to_sun_norm > 1e-9:
                sun_dir = sat_to_sun_m / sat_to_sun_norm
            else:
                sun_dir = np.zeros(3, dtype=float)

            incidence = max(0.0, float(np.dot(sail_normal_eci, sun_dir)))
            if solar_flux > 0.0 and incidence > 0.0:
                solar_pressure = solar_flux / SPEED_OF_LIGHT_M_S
                solar_force_mag = (
                    solar_pressure * effective_sail_area_m2 * (1.0 + args.reflectivity) * (incidence**2)
                )
                solar_force_n = -solar_force_mag * sail_normal_eci
            else:
                solar_force_n = np.zeros(3, dtype=float)
            solar_force_active = bool(np.linalg.norm(solar_force_n) > 0.0)

            total_force_n = drag_force_n + solar_force_n
            force_mag = float(np.linalg.norm(total_force_n))
            max_force_n = max(max_force_n, force_mag)
            min_force_n = min(min_force_n, force_mag)

            drag_accel_m_s2 = drag_force_n / args.mass_kg
            solar_accel_m_s2 = solar_force_n / args.mass_kg
            accel_m_s2 = drag_accel_m_s2 + solar_accel_m_s2
            gravity_m_s2 = -MU_EARTH_M3_S2 * r_eci_m / (r_norm_m**3)
            total_accel_m_s2 = gravity_m_s2 + accel_m_s2

            if k < total_steps - 1:
                delta_v_total_m_s += float(np.linalg.norm(accel_m_s2)) * dt_s
                delta_v_drag_m_s += float(np.linalg.norm(drag_accel_m_s2)) * dt_s
                delta_v_solar_m_s += float(np.linalg.norm(solar_accel_m_s2)) * dt_s
                delta_v_axis_m_s += accel_m_s2 * dt_s

            drag_force_body = inertial_to_body(c_ib, drag_force_n)
            solar_force_body = inertial_to_body(c_ib, solar_force_n)
            pressure_torque_body = np.cross(cp_offset_body_m, drag_force_body + solar_force_body)

            r_hat_body = inertial_to_body(c_ib, r_eci_m / r_norm_m)
            gravity_gradient_torque_body = (
                3.0
                * MU_EARTH_M3_S2
                / (r_norm_m**3)
                * np.cross(r_hat_body, inertia_body @ r_hat_body)
            )

            total_torque_body = pressure_torque_body + gravity_gradient_torque_body
            torque_history_nm.append(total_torque_body.copy())
            if k < total_steps - 1:
                torque_integral_nms += total_torque_body * dt_s
                if attitude_mode == "dynamic":
                    # RK4 integration of rotational dynamics.
                    # Torque is treated as constant over the substep (frozen-torque).
                    def _rot_deriv(
                        w: np.ndarray, c: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
                        w_dot = inertia_inv @ (
                            total_torque_body - np.cross(w, inertia_body @ w)
                        )
                        c_dot_ = c @ skew(w)
                        return w_dot, c_dot_

                    k1_w, k1_c = _rot_deriv(omega_body, c_ib)
                    k2_w, k2_c = _rot_deriv(
                        omega_body + 0.5 * dt_s * k1_w,
                        c_ib + 0.5 * dt_s * k1_c,
                    )
                    k3_w, k3_c = _rot_deriv(
                        omega_body + 0.5 * dt_s * k2_w,
                        c_ib + 0.5 * dt_s * k2_c,
                    )
                    k4_w, k4_c = _rot_deriv(
                        omega_body + dt_s * k3_w,
                        c_ib + dt_s * k3_c,
                    )
                    omega_body = omega_body + (dt_s / 6.0) * (
                        k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w
                    )
                    c_ib = reorthonormalize(
                        c_ib + (dt_s / 6.0) * (k1_c + 2.0 * k2_c + 2.0 * k3_c + k4_c)
                    )

                    if spin_stabilize_x_axis:
                        # Idealized spin stabilization: constrain to pure body-x spin.
                        omega_body = np.array([spin_rate_rad_s, 0.0, 0.0], dtype=float)

            monitor_runtime_state(
                diagnostics=runtime_diagnostics,
                step_index=k,
                r_eci_km=r_eci_km,
                v_eci_km_s=v_eci_km_s,
                c_ib=c_ib,
                omega_body=omega_body,
                deployment_state=deployment_state,
                altitude_km=alt_km,
            )

            current_elements = elements_from_state(r_eci_km, v_eci_km_s)
            sim_time_history_s.append(k * dt_s)
            euler_history_deg.append(euler_zyx_from_c_ib_deg(c_ib))
            omega_history_rad_s.append(omega_body.copy())
            delta_v_axis_history_m_s.append(delta_v_axis_m_s.copy())

            writer.writerow(
                {
                    "time_utc": when.isoformat(),
                    "orbit_index": orbit_index,
                    "step_in_orbit": step_in_orbit,
                    "x_eci_km": f"{r_eci_km[0]:.6f}",
                    "y_eci_km": f"{r_eci_km[1]:.6f}",
                    "z_eci_km": f"{r_eci_km[2]:.6f}",
                    "latitude_deg": f"{lat_deg:.6f}",
                    "longitude_deg": f"{lon_deg:.6f}",
                    "altitude_km": f"{alt_km:.6f}",
                    "atmos_density_kg_m3": f"{rho_kg_m3:.6e}",
                    "exospheric_temp_k": f"{texo_k:.3f}",
                    "local_temp_k": f"{tlocal_k:.3f}",
                    "solar_flux_w_m2": f"{solar_flux:.6f}",
                    "sunlit": str(solar_force_active),
                    "sun_elevation_sin": f"{sun_elev_sin:.6f}",
                    "solar_horizon_factor": f"{solar_horizon_factor:.6f}",
                    "force_total_n": f"{force_mag:.6e}",
                    "force_drag_n": f"{np.linalg.norm(drag_force_n):.6e}",
                    "force_solar_n": f"{np.linalg.norm(solar_force_n):.6e}",
                    "torque_x_nm": f"{total_torque_body[0]:.6e}",
                    "torque_y_nm": f"{total_torque_body[1]:.6e}",
                    "torque_z_nm": f"{total_torque_body[2]:.6e}",
                    "deployment_state": f"{deployment_state:.6f}",
                    "effective_sail_area_m2": f"{effective_sail_area_m2:.6f}",
                    "initial_omega_x_deg_s": f"{initial_omega_body_deg_s[0]:.6f}",
                    "initial_omega_y_deg_s": f"{initial_omega_body_deg_s[1]:.6f}",
                    "initial_omega_z_deg_s": f"{initial_omega_body_deg_s[2]:.6f}",
                    "initial_deployment_state": f"{initial_deployment_state:.6f}",
                    "deployment_rate_per_s": f"{deployment_rate_target_per_s:.6e}",
                    "deployment_rate_ramp_s": f"{deployment_rate_ramp_s:.6f}",
                    "a_km": f"{current_elements.a_km:.6f}",
                    "e": f"{current_elements.e:.9f}",
                    "i_deg": f"{current_elements.i_deg:.6f}",
                    "raan_deg": f"{current_elements.raan_deg:.6f}",
                    "argp_deg": f"{current_elements.argp_deg:.6f}",
                    "nu_deg": f"{current_elements.nu_deg:.6f}",
                }
            )

            if k < total_steps - 1:
                v_eci_m_s = v_eci_m_s + total_accel_m_s2 * dt_s
                r_eci_m = r_eci_m + v_eci_m_s * dt_s
                r_eci_km = r_eci_m / 1000.0
                v_eci_km_s = v_eci_m_s / 1000.0
                deployment_state = float(
                    np.clip(deployment_state + deployment_rate_per_s * dt_s, 0.0, 1.0)
                )

    final_elements = elements_from_state(r_eci_km, v_eci_km_s)

    print(f"Simulated {num_orbits} orbit(s) in {total_steps} steps.")
    print(f"Reference orbital period: {period_s:.3f} s")
    print(f"Sail area: {HEX_AREA_M2:.6f} m^2 (regular hexagon, longest diameter = 1.0 m)")
    print(
        "Initial pointing axis selections: "
        f"startup={args.initial_pointing_axis}, "
        f"velocity_mode={args.velocity_pointing_axis}"
    )
    print(
        "Initial attitude rate [deg/s] (body xyz): "
        f"[{initial_omega_body_deg_s[0]:.6f}, {initial_omega_body_deg_s[1]:.6f}, {initial_omega_body_deg_s[2]:.6f}]"
    )
    print(
        "Initial attitude rate [rad/s] (body xyz): "
        f"[{initial_omega_body_rad_s[0]:.6e}, {initial_omega_body_rad_s[1]:.6e}, {initial_omega_body_rad_s[2]:.6e}]"
    )
    print(
        "Initial deployment state and command: "
        f"state={initial_deployment_state:.6f}, "
        f"rate={deployment_rate_target_per_s:.6e} 1/s, "
        f"ramp={deployment_rate_ramp_s:.3f} s"
    )
    component_delta_v_sum_m_s = delta_v_drag_m_s + delta_v_solar_m_s
    drag_share_pct = 100.0 * delta_v_drag_m_s / component_delta_v_sum_m_s if component_delta_v_sum_m_s > 0.0 else 0.0
    solar_share_pct = 100.0 * delta_v_solar_m_s / component_delta_v_sum_m_s if component_delta_v_sum_m_s > 0.0 else 0.0

    print(f"Total delta-v over simulation (net non-grav): {delta_v_total_m_s:.6e} m/s")
    print(
        "Delta-v components over simulation: "
        f"drag={delta_v_drag_m_s:.6e} m/s ({drag_share_pct:.2f}%), "
        f"solar={delta_v_solar_m_s:.6e} m/s ({solar_share_pct:.2f}%)"
    )
    print(
        "Integrated torque over simulation [N*m*s] (body frame): "
        f"Tx={torque_integral_nms[0]:.6e}, "
        f"Ty={torque_integral_nms[1]:.6e}, "
        f"Tz={torque_integral_nms[2]:.6e}"
    )
    print(f"Highest force over simulation: {max_force_n:.6e} N")
    print(f"Lowest force over simulation: {min_force_n:.6e} N")
    print(
        "Final orbital elements: "
        f"a={final_elements.a_km:.6f} km, "
        f"e={final_elements.e:.9f}, "
        f"i={final_elements.i_deg:.6f} deg, "
        f"RAAN={final_elements.raan_deg:.6f} deg, "
        f"argp={final_elements.argp_deg:.6f} deg, "
        f"nu={final_elements.nu_deg:.6f} deg"
    )
    
    # Compute and display actuator-sizing summary
    actuator_result = actuator_sizing_from_disturbances(
        torque_history_nm, dt_s, inertia_body, args.mass_kg
    )
    print(
        "Actuator sizing (from disturbance torque history): "
        f"max_control_torque={actuator_result.max_control_torque_nm:.6e} N·m, "
        f"rw_momentum_capacity={actuator_result.rw_momentum_capacity_nms:.6e} N·m·s, "
        f"equiv_cp_shift_authority={actuator_result.equivalent_cp_shift_authority_m:.6e} m"
    )

    if args.plot_results:
        plot_attitude_and_omega_histories(
            time_s=np.asarray(sim_time_history_s, dtype=float),
            euler_deg_hist=np.asarray(euler_history_deg, dtype=float),
            omega_body_rad_s_hist=np.asarray(omega_history_rad_s, dtype=float),
            delta_v_axis_hist_m_s=np.asarray(delta_v_axis_history_m_s, dtype=float),
            disturbance_torque_body_nm_hist=np.asarray(torque_history_nm, dtype=float),
            show_non_blocking=bool(args.plot_show_non_blocking),
            save_png=bool(args.plot_save_png),
            output_dir=str(args.plot_output_dir),
        )

    if args.enable_validation:
        validation_checks = run_validation_harness(initial_elements, inertia_body, runtime_diagnostics)
        passed_checks, failed_checks = write_validation_summary(
            args.validation_summary_file,
            validation_checks,
        )
        overall = "PASS" if failed_checks == 0 else "FAIL"
        print(
            "Validation harness result: "
            f"{overall} ({passed_checks}/{len(validation_checks)} checks passed)"
        )
        print(f"Validation summary: {args.validation_summary_file}")

    print(f"Output CSV: {args.output}")


if __name__ == "__main__":
    main()
