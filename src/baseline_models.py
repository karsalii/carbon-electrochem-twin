from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def save_corr_heatmap(
    df: pd.DataFrame,
    title: str,
    out_path: Path,
    drop_cols: list[str] | None = None,
) -> None:
    num_df = df.select_dtypes(include="number").copy()
    if drop_cols:
        num_df = num_df.drop(columns=[c for c in drop_cols if c in num_df.columns])

    # Tekil / sabit veya cok seyrek sutunlari temizle (beyaz kareleri onler)
    valid_cols = [c for c in num_df.columns if num_df[c].nunique(dropna=True) >= 2 and num_df[c].notna().sum() >= 5]
    num_df = num_df[valid_cols]

    if num_df.shape[1] < 2:
        return
    corr = num_df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            val = corr.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def evaluate_models(
    name: str,
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    cat_cols: list[str],
) -> None:
    sub = df.dropna(subset=[target_col]).copy()
    valid_features = [c for c in feature_cols if c in sub.columns]
    valid_cats = [c for c in cat_cols if c in valid_features]
    num_cols = [c for c in valid_features if c not in valid_cats]

    X = sub[valid_features]
    y = sub[target_col].to_numpy(dtype=float)
    groups = sub["paper_id"].to_numpy()

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median", keep_empty_features=True), num_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                valid_cats,
            ),
        ]
    )

    models = {
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        ),
    }

    n_groups = len(np.unique(groups))
    print(f"\n=== {name} | target={target_col} | n={len(sub)} | papers={n_groups} ===")
    print(f"  features: {valid_features}")

    cv_setups = [("KFold(5)", KFold(n_splits=5, shuffle=True, random_state=42), False)]
    if n_groups >= 3:
        cv_setups.append((f"GroupKFold({min(5, n_groups)})", GroupKFold(n_splits=min(5, n_groups)), True))

    for cv_label, splitter, use_group in cv_setups:
        print(f"  --- CV: {cv_label} ---")
        for model_name, reg in models.items():
            pipe = Pipeline(steps=[("pre", pre), ("model", reg)])
            preds = np.zeros_like(y, dtype=float)

            splits = splitter.split(X, y, groups) if use_group else splitter.split(X, y)
            for train_idx, val_idx in splits:
                pipe.fit(X.iloc[train_idx], y[train_idx])
                preds[val_idx] = pipe.predict(X.iloc[val_idx])

            r2 = r2_score(y, preds)
            mae = mean_absolute_error(y, preds)
            print(f"    {model_name:13s} -> R2: {r2:+.3f} | MAE: {mae:.3f}")


def main() -> None:
    water = pd.read_csv(DATA_DIR / "data_water_treatment.csv")
    carbon = pd.read_csv(DATA_DIR / "data_carbon_energy.csv")

    # Temiz korelasyon isi haritalari (seyrek/tekil sutunlar haric)
    save_corr_heatmap(
        water,
        "Water Treatment Numeric Correlation (Filtered)",
        OUT_DIR / "corr_water.png",
        drop_cols=["reuse_cycle", "is_catalytic", "is_replicate", "exact_dup_flag"],
    )
    save_corr_heatmap(
        carbon,
        "Carbon & Energy Numeric Correlation (Filtered)",
        OUT_DIR / "corr_carbon.png",
        drop_cols=["power_density_W_kg"],
    )

    # Filtrelenmis modeller
    evaluate_models(
        name="Water Treatment",
        df=water,
        target_col="removal_pct",
        feature_cols=[
            "process_family",
            "control_mode",
            "process_type",
            "pollutant",
            "ph",
            "current_density_mA_cm2",
            "time_min",
        ],
        cat_cols=[
            "process_family",
            "control_mode",
            "process_type",
            "pollutant",
        ],
    )

    evaluate_models(
        name="Carbon Energy",
        df=carbon,
        target_col="capacitance_F_g",
        feature_cols=[
            "precursor",
            "activation_temp_C",
            "surface_area_m2_g",
            "current_density_A_g",
            "esr_ohm",
        ],
        cat_cols=["precursor"],
    )


if __name__ == "__main__":
    main()