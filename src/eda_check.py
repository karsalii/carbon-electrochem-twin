from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")

def audit_dataset(filename: str, target_col: str, expected_cols: list[str]) -> None:
    path = DATA_DIR / filename
    df = pd.read_csv(path)

    print(f"\n=== {filename} ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} cols")

    missing_cols = [c for c in expected_cols if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in expected_cols]
    if missing_cols or extra_cols:
        print(f"COLUMN MISMATCH -> missing={missing_cols}, extra={extra_cols}")

    print("\nRow count by paper_id:")
    print(df["paper_id"].value_counts(dropna=False).to_string())

    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        print("\nNumeric summary (min / median / max):")
        summary = df[numeric_cols].agg(["min", "median", "max"]).T
        print(summary.to_string())

    if target_col in df.columns:
        valid_target = df[target_col].dropna()
        print(f"\nValid target ({target_col}): {len(valid_target)} / {len(df)}")
        if "removal_pct" == target_col:
            out_of_range = df[(df[target_col] < 0) | (df[target_col] > 100)]
            if not out_of_range.empty:
                print(f"WARNING: {len(out_of_range)} rows outside [0, 100]!")

def main() -> None:
    water_cols = [
        "paper_id", "process_type", "pollutant", "catalyst_electrode",
        "ph", "current_density_mA_cm2", "catalyst_dose_g_L", "time_min",
        "removal_pct", "sec_kWh_m3", "reuse_cycle",
    ]
    carbon_cols = [
        "paper_id", "precursor", "activation_temp_C", "ash_content_pct",
        "surface_area_m2_g", "current_density_A_g", "capacitance_F_g",
        "energy_density_Wh_kg", "power_density_W_kg", "esr_ohm",
        "cycle_retention_pct", "cycle_count",
    ]

    audit_dataset("data_water_treatment.csv", "removal_pct", water_cols)
    audit_dataset("data_carbon_energy.csv", "capacitance_F_g", carbon_cols)

if __name__ == "__main__":
    main()