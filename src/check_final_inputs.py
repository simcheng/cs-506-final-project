"""Fail-fast validation for local inputs required by the final notebook."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MONTHS = ("2024-02", "2024-10", "2025-03", "2025-11")


def find_one(directory: Path, pattern: str) -> list[Path]:
    return sorted(directory.rglob(pattern)) if directory.exists() else []


def main() -> int:
    missing = []
    alerts = ROOT / "datasets" / "lamp" / "LAMP_RT_ALERTS.parquet"
    if not alerts.is_file():
        missing.append(str(alerts.relative_to(ROOT)))

    for month in REQUIRED_MONTHS:
        for label, directory, pattern in (
            ("headway", ROOT / "datasets" / "headway", f"{month}_Headway*.csv"),
            ("travel time", ROOT / "datasets" / "travelTime", f"{month}_LR*TravelTimes.csv"),
        ):
            matches = find_one(directory, pattern)
            if not matches:
                missing.append(f"{directory.relative_to(ROOT)}/**/{pattern} ({label}, {month})")
            elif len(matches) > 1:
                found = ", ".join(str(p.relative_to(ROOT)) for p in matches)
                missing.append(f"ambiguous {label} input for {month}: {found}")

    if missing:
        print("Missing or ambiguous inputs required by the final notebook:")
        for item in missing:
            print(f"  - {item}")
        print("See README.md > 1. Build and run for required inputs and placement details.")
        return 1

    print("All local inputs for the final notebook are present and unambiguous.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
