# Solar Sail Orbital Environment Simulator

This program simulates one or multiple consecutive orbits from six classical orbital elements and reports:

- Inertial position in ECI (GCRS) frame
- Atmospheric conditions via NRLMSISE-00
- Solar conditions (solar flux and eclipse/sunlit state)
- Updated osculating orbital elements derived from the propagated state

It uses publicly available spaceflight research software:

- `astropy` for time systems and reference-frame transformations
- `nrlmsise00` for the NRLMSISE-00 atmospheric model

## Run

Set the inputs in parameters.py, then run:

```bash
uv run python main.py
```

Example (LEO-like orbit, 3 consecutive orbits):

```bash
uv run python main.py
```

## Inputs

- `A_KM`: semi-major axis in km
- `E`: eccentricity
- `I_DEG`: inclination in degrees
- `RAAN_DEG`: right ascension of ascending node in degrees
- `ARGP_DEG`: argument of perigee in degrees
- `NU_DEG`: true anomaly at epoch in degrees

- `STEPS`: number of samples per orbit
- `NUM_ORBITS`: number of consecutive orbits to simulate

Other optional parameters:

- `EPOCH`: ISO-8601 UTC timestamp (default: current UTC)
- `F107`: daily F10.7 index for NRLMSISE-00
- `F107A`: 81-day average F10.7 index for NRLMSISE-00
- `AP`: daily Ap index for NRLMSISE-00
- `OUTPUT`: CSV output path
- `ATTITUDE_MODE`: attitude propagation mode (`"dynamic"`, `"velocity_pointing"`, or `"static_pointing"`)
- `VELOCITY_POINTING_AXIS`: body axis aligned with velocity when using `"velocity_pointing"`
- `INITIAL_POINTING_AXIS`: body axis aligned with the initial velocity direction when using `"dynamic"` or `"static_pointing"`; applied once at startup
- `SPIN_STABILIZE_X_AXIS`: enable idealized spin stabilization about body +x (dynamic mode only)
- `SPIN_RATE_DEG_S`: commanded body +x spin rate in deg/s when spin stabilization is enabled
- `INITIAL_OMEGA_BODY_DEG_S`: optional initial body rate `[wx, wy, wz]` in deg/s (default EarthCup-style `+x` spin)
- `INITIAL_DEPLOYMENT_STATE`: optional initial deployment fraction in `[0, 1]`
- `DEPLOYMENT_RATE_PER_S`: optional deployment-rate command in 1/s
- `DEPLOYMENT_RATE_RAMP_S`: optional startup ramp duration in seconds for deployment-rate command
- `USE_ADBSAT_AERO_TABLE`: if `True`, read aerodynamic coefficients from a precomputed ADBSat table
- `AERO_COEFF_TABLE_CSV`: CSV path for the normalized aerodynamic lookup table (`alt_km`, `aoa_deg`, `cp`, `cn`, `ct`)
- `AERO_ACCOM_THERMAL`: thermal accommodation coefficient used in free-molecular aerodynamic coefficients
- `AERO_ACCOM_ENERGY`: energy accommodation coefficient used in free-molecular aerodynamic coefficients
- `ENABLE_VALIDATION`: run validation harness after propagation (`True` by default)
- `VALIDATION_SUMMARY_FILE`: output path for pass/fail validation summary text report
- `PLOT_RESULTS`: generate end-of-run attitude and angular-velocity plots
- `PLOT_SHOW_NON_BLOCKING`: display plots with non-blocking `matplotlib` show behavior
- `PLOT_SAVE_PNG`: save timestamped PNG figures for attitude and angular velocity
- `PLOT_OUTPUT_DIR`: output folder used when saving PNG plot files

## ADBSat Coefficient Workflow

You can generate free-molecular aerodynamic coefficient data with ADBSat/ADBSat-PyVersion and feed it into this simulator.

1. Generate/export aerodynamic coefficient CSV data with ADBSat or ADBSat-PyVersion (`nhcrisp/ADBSat` or `jovbos2208/ADBSat-PyVersion`).
2. Normalize the exported files into one lookup table:

```bash
uv run python tools/build_adbsat_aero_table.py <adbsat_csv_or_folder> --output adbsat_aero_coefficients.csv
```

3. In parameters.py set:
	- `USE_ADBSAT_AERO_TABLE = True`
	- `AERO_COEFF_TABLE_CSV = "adbsat_aero_coefficients.csv"`
4. Run the propagation as normal.

When the ADBSat table is enabled, aerodynamic coefficients are interpolated in altitude and angle of attack. Otherwise, a built-in analytical free-molecular model is used.

## Output

CSV columns include time, orbit index, ECI position, latitude/longitude/altitude, atmospheric density and temperatures, solar flux/sunlit state, forces/torques, deployment state/effective sail area, selected initial attitude/deployment state, and orbital elements (`a_km`, `e`, `i_deg`, `raan_deg`, `argp_deg`, `nu_deg`) at each sample.

When validation is enabled, the simulator also writes a validation summary file with pass/fail checks for:

- Two-body orbital energy and angular-momentum conservation
- Analytic benchmark cases
- Step-size convergence behavior
- Zero-torque rigid-body behavior
- SRP suppression in eclipse
- Runtime attitude orthonormality/determinant bounds
- NaN/Inf and unphysical-state detection

When plotting is enabled, the simulator generates four figures at the end of each run:

- Attitude history as ZYX Euler angles (roll, pitch, yaw) vs time
- Angular-rate history (`ωx`, `ωy`, `ωz`) vs time
- Cumulative delta-v history (`Δvx`, `Δvy`, `Δvz`) vs time in ECI axes
- Disturbance torque history (`τx`, `τy`, `τz`) vs time in body axes

Plots can be shown non-blocking for interactive use and/or saved to timestamped PNG files for batch workflows.
