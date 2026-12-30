from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def compute_pareto_front(df: pd.DataFrame, x_col: str, y_col: str, minimize_x: bool = True, maximize_y: bool = True) -> pd.DataFrame:
    """2 amaçlı optimizasyon için Pareto baskın olmayan (non-dominated) noktaları bulur."""
    sub = df.dropna(subset=[x_col, y_col]).copy()
    if sub.empty:
        return sub

    xs = sub[x_col].to_numpy(dtype=float)
    ys = sub[y_col].to_numpy(dtype=float)

    is_pareto = np.ones(len(sub), dtype=bool)
    for i in range(len(sub)):
        for j in range(len(sub)):
            if i == j:
                continue
            better_or_eq_x = (xs[j] <= xs[i]) if minimize_x else (xs[j] >= xs[i])
            better_or_eq_y = (ys[j] >= ys[i]) if maximize_y else (ys[j] <= ys[i])
            strictly_better = ((xs[j] < xs[i]) if minimize_x else (xs[j] > xs[i])) or (
                (ys[j] > ys[i]) if maximize_y else (ys[j] < ys[i])
            )
            if better_or_eq_x and better_or_eq_y and strictly_better:
                is_pareto[i] = False
                break

    pareto_df = sub[is_pareto].sort_values(by=x_col, ascending=minimize_x).reset_index(drop=True)
    return pareto_df


def plot_pareto(
    all_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    out_path: Path,
) -> None:
    sub = all_df.dropna(subset=[x_col, y_col])
    if sub.empty:
        print(f"[UYARI] {title} için yeterli ortak veri yok.")
        return

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(sub[x_col], sub[y_col], color="#64748b", alpha=0.6, s=45, label="Tüm Deneysel Noktalar")
    ax.scatter(pareto_df[x_col], pareto_df[y_col], color="#dc2626", s=85, zorder=5, label="Pareto Optimum Sınırı")
    ax.plot(pareto_df[x_col], pareto_df[y_col], color="#dc2626", linestyle="--", linewidth=1.8, zorder=4)

    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    water = pd.read_csv(DATA_DIR / "data_water_treatment.csv")
    carbon = pd.read_csv(DATA_DIR / "data_carbon_energy.csv")

    # 1) Su Arıtımı: min SEC (kWh/m3) vs max Removal (%)
    water_pareto = compute_pareto_front(
        water, x_col="sec_kWh_m3", y_col="removal_pct", minimize_x=True, maximize_y=True
    )
    plot_pareto(
        all_df=water,
        pareto_df=water_pareto,
        x_col="sec_kWh_m3",
        y_col="removal_pct",
        x_label="Özgül Enerji Tüketimi, SEC (kWh/m³)  [↓ Daha iyi]",
        y_label="Kirletici / KOİ Giderimi (%)  [↑ Daha iyi]",
        title="Su Arıtımı Pareto Sınırı (Enerji vs. Giderim)",
        out_path=OUT_DIR / "pareto_water.png",
    )

    print("\n=== SU ARITIMI PARETO OPTIMUM NOKTALARI (min SEC, max Giderim) ===")
    water_cols = ["paper_id", "process_family", "pollutant", "ph", "current_density_mA_cm2", "time_min", "sec_kWh_m3", "removal_pct"]
    existing_w = [c for c in water_cols if c in water_pareto.columns]
    print(water_pareto[existing_w].to_string(index=False))

    # 2) Karbon & Enerji: min ESR (ohm) vs max Capacitance (F/g)
    carbon_pareto = compute_pareto_front(
        carbon, x_col="esr_ohm", y_col="capacitance_F_g", minimize_x=True, maximize_y=True
    )
    plot_pareto(
        all_df=carbon,
        pareto_df=carbon_pareto,
        x_col="esr_ohm",
        y_col="capacitance_F_g",
        x_label="İç Direnç, ESR (Ω)  [↓ Daha iyi]",
        y_label="Özgül Kapasitans (F/g)  [↑ Daha iyi]",
        title="Karbon & Enerji Pareto Sınırı (ESR vs. Kapasitans)",
        out_path=OUT_DIR / "pareto_carbon.png",
    )

    print("\n=== KARBON & ENERJI PARETO OPTIMUM NOKTALARI (min ESR, max Kapasitans) ===")
    carbon_cols = ["paper_id", "precursor", "activation_temp_C", "surface_area_m2_g", "current_density_A_g", "esr_ohm", "capacitance_F_g"]
    existing_c = [c for c in carbon_cols if c in carbon_pareto.columns]
    print(carbon_pareto[existing_c].to_string(index=False))

    # Pareto tablolarını CSV olarak kaydet (Streamlit arayüzü doğrudan okuyacak)
    water_pareto.to_csv(OUT_DIR / "pareto_water.csv", index=False)
    carbon_pareto.to_csv(OUT_DIR / "pareto_carbon.csv", index=False)
    print("\n[TAMAM] Grafikler ve CSV çıktıları 'outputs/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()