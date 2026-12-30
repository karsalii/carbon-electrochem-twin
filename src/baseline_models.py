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


def save_corr_heatmap(df: pd.DataFrame, title: str, out_path: Path) -> None:
    num_df = df.select_dtypes(include="number")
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
    X = sub[feature_cols]
    y = sub[target_col].to_numpy(dtype=float)
    groups = sub["paper_id"].to_numpy()

    num_cols = [c for c in feature_cols if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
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
    use_group = n_groups >= 3
    splitter = GroupKFold(n_splits=min(5, n_groups)) if use_group else KFold(n_splits=5, shuffle=True, random_state=42)
    split_label = "GroupKFold(paper_id)" if use_group else "KFold"

    print(f"\n=== {name} | target={target_col} | n={len(sub)} | cv={split_label} ===")
    for model_name, reg in models.items():
        pipe = Pipeline(steps=[("pre", pre), ("model", reg)])
        preds = np.zeros_like(y, dtype=float)

        splits = splitter.split(X, y, groups) if use_group else splitter.split(X, y)
        for train_idx, val_idx in splits:
            pipe.fit(X.iloc[train_idx], y[train_idx])
            preds[val_idx] = pipe.predict(X.iloc[val_idx])

        r2 = r2_score(y, preds)
        mae = mean_absolute_error(y, preds)
        print(f"  {model_name:13s} -> R2: {r2:+.3f} | MAE: {mae:.3f}")


def main() -> None:
    water = pd.read_csv(DATA_DIR / "data_water_treatment.csv")
    carbon = pd.read_csv(DATA_DIR / "data_carbon_energy.csv")

    save_corr_heatmap(water, "Water Treatment Numeric Correlation", OUT_DIR / "corr_water.png")
    save_corr_heatmap(carbon, "Carbon & Energy Numeric Correlation", OUT_DIR / "corr_carbon.png")

    evaluate_models(
        name="Water Treatment",
        df=water,
        target_col="removal_pct",
        feature_cols=[
            "process_family",
            "control_mode",
            "pollutant",
            "catalyst_electrode",
            "is_catalytic",
            "ph",
            "current_density_mA_cm2",
            "catalyst_dose_g_L",
            "dose_status",
            "time_min",
            "metric_type",
            "reuse_cycle",
        ],
        cat_cols=[
            "process_family",
            "control_mode",
            "pollutant",
            "catalyst_electrode",
            "dose_status",
            "metric_type",
        ],
    )

    evaluate_models(
        name="Carbon Energy",
        df=carbon,
        target_col="capacitance_F_g",
        feature_cols=[
            "precursor",
            "activation_temp_C",
            "ash_content_pct",
            "surface_area_m2_g",
            "current_density_A_g",
            "esr_ohm",
        ],
        cat_cols=["precursor"],
    )


if __name__ == "__main__":
    main()