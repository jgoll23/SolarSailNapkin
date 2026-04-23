from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


ALT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*km", re.IGNORECASE)


def _find_column(header: list[str], candidates: tuple[str, ...], required: bool = True) -> int | None:
    lowered = [h.strip().lower() for h in header]
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lowered:
            return lowered.index(key)
    if required:
        raise ValueError(f"Missing required column. Expected one of: {candidates}")
    return None


def _read_single_file(path: Path, forced_alt_km: float | None) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if len(rows) < 2:
        return []

    header = rows[0]
    i_alt = _find_column(header, ("alt_km", "altitude_km", "height_km"), required=False)
    i_aoa = _find_column(header, ("aoa_deg", "aoa", "angle_of_attack_deg", "alpha_deg"))
    i_cp = _find_column(header, ("cp", "c_p", "pressure_coefficient"))
    i_cn = _find_column(header, ("cn", "c_n", "normal_coefficient"))
    i_ct = _find_column(header, ("ct", "c_t", "tangential_coefficient"), required=False)

    out: list[dict[str, float]] = []
    for row in rows[1:]:
        if not row or all(not cell.strip() for cell in row):
            continue

        if i_alt is not None:
            alt_km = float(row[i_alt])
        elif forced_alt_km is not None:
            alt_km = float(forced_alt_km)
        else:
            raise ValueError(f"No altitude column in {path} and no altitude supplied from filename.")

        aoa_deg = float(row[i_aoa])
        cp = float(row[i_cp])
        cn = float(row[i_cn])
        ct = float(row[i_ct]) if i_ct is not None else 0.0

        out.append(
            {
                "alt_km": alt_km,
                "aoa_deg": aoa_deg,
                "cp": cp,
                "cn": cn,
                "ct": ct,
            }
        )

    return out


def _altitude_from_name(path: Path) -> float | None:
    match = ALT_RE.search(path.stem)
    if match is None:
        return None
    return float(match.group(1))


def build_table(input_path: Path, output_csv: Path) -> None:
    rows: list[dict[str, float]] = []

    if input_path.is_file():
        rows.extend(_read_single_file(input_path, forced_alt_km=_altitude_from_name(input_path)))
    elif input_path.is_dir():
        for path in sorted(input_path.glob("*.csv")):
            rows.extend(_read_single_file(path, forced_alt_km=_altitude_from_name(path)))
    else:
        raise ValueError(f"Input path does not exist: {input_path}")

    if not rows:
        raise ValueError("No usable coefficient rows were found in the provided input path.")

    rows.sort(key=lambda r: (r["alt_km"], r["aoa_deg"]))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["alt_km", "aoa_deg", "cp", "cn", "ct"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize ADBSat/ADBSat-PyVersion CSV outputs to an altitude/AoA coefficient table "
            "for SolarSailCalc interpolation."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help=(
            "Path to a single CSV or directory of CSV files exported from ADBSat workflows. "
            "If altitude is not in a column, a '*<alt>km*.csv' filename is used."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("adbsat_aero_coefficients.csv"),
        help="Output normalized coefficient table CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_table(args.input_path, args.output)
    print(f"Wrote normalized ADBSat aerodynamic table: {args.output}")


if __name__ == "__main__":
    main()
