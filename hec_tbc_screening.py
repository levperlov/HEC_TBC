"""
Course Project: Fundamental Numerical Calculations
Topic 2: High-Entropy Ceramics for Thermal Barrier Coatings (TBC)
Complete Pipeline:
  1. Data Loading, Cleaning & Schema Validation
  2. Numerical Methods (Interpolation, QR Least Squares, Matrix Normalization,
     Weighted Sum vs. TOPSIS Ranking, Pareto Optimization, Floating-Point & Monte Carlo Error Analysis)
  3. Matplotlib Visualizations & Results Export (Excel + CSV)

Dependencies: numpy, pandas, matplotlib, openpyxl
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_FILE = "HEC_DB_TBC_Stage1.xlsx"
SHEET_NAME = "HEC Database"

# TBC Screening Targets (Literature benchmarks for Ni-based superalloy + bond coat)
TARGET_CTE = 11.5        # 10^-6 K^-1 (ideal match to metallic bond coat / superalloy)
MAX_K_FILTER = 1.5       # W/(m·K) (strictly lower than conventional 7-8YSZ ~ 2.4 W/(m·K))
CTE_MIN_FILTER = 10.0    # 10^-6 K^-1
CTE_MAX_FILTER = 12.8    # 10^-6 K^-1

# Ranking weights: [w_k (low thermal conductivity), w_cte (closeness to target CTE)]
WEIGHTS = np.array([0.60, 0.40], dtype=np.float64)

# Reference temperature for multi-point k(T) interpolation comparison
T_INTERP_REF = 500.0     # °C (inside measured intervals of all multi-T materials)

# Monte Carlo error analysis parameters
MC_RUNS = 5000
REL_UNCERTAINTY = 0.05   # ±5% typical experimental measurement uncertainty (1-sigma = 5%)
RANDOM_SEED = 42


# =============================================================================
# MODULE 1: DATA LOADING, CLEANING & VALIDATION
# =============================================================================
def load_and_validate_database(filepath: str, sheet_name: str) -> tuple[pd.DataFrame, dict]:
    """Load HEC-DB Excel file and run strict data-quality validation checks."""
    xls = pd.ExcelFile(filepath)
    if sheet_name not in xls.sheet_names:
        raise ValueError(f"Sheet '{sheet_name}' not found. Available: {xls.sheet_names}")

    df = pd.read_excel(filepath, sheet_name=sheet_name)

    required_cols = [
        "Material ID", "Composition / Formula", "Material class",
        "Structure / State", "Synthesis method", "Application",
        "Property", "Value", "Unit", "Test conditions",
        "Data type", "Reference (DOI / URL)", "Notes"
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required template columns: {missing_cols}")

    # Clean whitespace in string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    # Validation report
    critical_cols = ["Material ID", "Composition / Formula", "Property", "Value", "Unit", "Data type", "Reference (DOI / URL)"]
    null_critical = df[critical_cols].isnull().sum().to_dict()

    # Check numeric validity (Rule 4: no zeros for missing values, no negative physical values)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    non_positive = df[df["Value"] <= 0]

    # Check exact duplicates on (Material ID, Property, Test conditions, Value, Reference)
    dup_mask = df.duplicated(subset=["Material ID", "Property", "Test conditions", "Value", "Reference (DOI / URL)"], keep=False)
    n_duplicates = int(dup_mask.sum())

    # Check unit consistency per Property
    unit_map = df.groupby("Property")["Unit"].nunique()
    inconsistent_units = unit_map[unit_map > 1].to_dict()

    # Check Data type separation (Rule 5)
    data_types = df["Data type"].value_counts().to_dict()

    # Parse measurement temperature (°C) where a single explicit temperature is reported
    df["Parsed_T_C"] = df["Test conditions"].apply(parse_single_temperature_c)

    report = {
        "total_rows": len(df),
        "unique_materials": int(df["Material ID"].nunique()),
        "unique_sources": int(df["Reference (DOI / URL)"].nunique()),
        "missing_critical_fields": sum(null_critical.values()),
        "non_positive_values": len(non_positive),
        "exact_duplicates": n_duplicates,
        "inconsistent_unit_properties": inconsistent_units,
        "data_types": data_types,
        "missing_synthesis_rows": int(df["Synthesis method"].isnull().sum()),
    }
    return df, report


def parse_single_temperature_c(cond: str) -> float:
    """
    Extract a single numerical measurement temperature in °C from 'Test conditions'.
    Returns np.nan for temperature ranges (e.g., '25–1500 °C') or unspecified conditions
    so ranges are never confused with point measurements.
    """
    if not isinstance(cond, str):
        return np.nan
    s = cond.strip()
    # Skip ranges like '25–1500 °C', 'RT–1200 °C', '400–1000 °C'
    if re.search(r"(\d+|RT)\s*[–\-]\s*\d+\s*°C", s):
        return np.nan
    if re.search(r"\bRoom temperature\b", s, flags=re.IGNORECASE):
        return 25.0
    m_c = re.search(r"(-?\d+(?:\.\d+)?)\s*°C", s)
    if m_c:
        return float(m_c.group(1))
    m_k = re.search(r"(\d+(?:\.\d+)?)\s*K\b", s)
    if m_k:
        return float(m_k.group(1)) - 273.15
    return np.nan


# =============================================================================
# MODULE 2: NUMERICAL ALGORITHMS (Transparent NumPy Implementations)
# =============================================================================
def piecewise_linear_interp(x_nodes: np.ndarray, y_nodes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """
    Explicit piecewise linear interpolation:
        y(x) = y_i + (y_{i+1} - y_i) / (x_{i+1} - x_i) * (x - x_i)
    Nodes must be sorted in ascending order of x.
    """
    order = np.argsort(x_nodes)
    xs = np.asarray(x_nodes, dtype=np.float64)[order]
    ys = np.asarray(y_nodes, dtype=np.float64)[order]
    xq = np.atleast_1d(np.asarray(x_eval, dtype=np.float64))
    yq = np.empty_like(xq, dtype=np.float64)

    for j, x in enumerate(xq):
        if x <= xs[0]:
            idx = 0
        elif x >= xs[-1]:
            idx = len(xs) - 2
        else:
            idx = int(np.searchsorted(xs, x) - 1)
        slope = (ys[idx + 1] - ys[idx]) / (xs[idx + 1] - xs[idx])
        yq[j] = ys[idx] + slope * (x - xs[idx])
    return yq


def lagrange_interp(x_nodes: np.ndarray, y_nodes: np.ndarray, x_eval: float) -> float:
    """
    Lagrange polynomial interpolation:
        P(x) = sum_{i=0}^{n-1} y_i * L_i(x),
        L_i(x) = prod_{j != i} (x - x_j) / (x_i - x_j)
    """
    xs = np.asarray(x_nodes, dtype=np.float64)
    ys = np.asarray(y_nodes, dtype=np.float64)
    n = len(xs)
    total = 0.0
    for i in range(n):
        basis = 1.0
        for j in range(n):
            if i != j:
                basis *= (x_eval - xs[j]) / (xs[i] - xs[j])
        total += ys[i] * basis
    return float(total)


def qr_least_squares_linear(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Solve linear regression y = beta_0 + beta_1 * x using QR decomposition
    (numerically more stable than normal equations A^T A beta = A^T y):
        A = Q R  =>  R beta = Q^T y
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    A = np.column_stack([np.ones_like(x), x])

    # Reduced QR factorization
    Q, R = np.linalg.qr(A, mode="reduced")
    qty = Q.T @ y

    # Back-substitution on 2x2 upper triangular R
    beta = np.zeros(2, dtype=np.float64)
    beta[1] = qty[1] / R[1, 1]
    beta[0] = (qty[0] - R[0, 1] * beta[1]) / R[0, 0]

    y_hat = A @ beta
    residuals = y - y_hat
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / len(y)))
    cond_A = float(np.linalg.cond(A))

    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "r2": float(r2),
        "rmse": rmse,
        "residual_l2_norm": float(np.linalg.norm(residuals, 2)),
        "cond_A": cond_A,
    }


def build_screening_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build material-level table for candidates having BOTH Thermal conductivity (k)
    and CTE (alpha). Uses the highest-temperature k measurement when multiple
    temperatures exist for the same material (closest to TBC operating regime).
    """
    k_rows = df[df["Property"] == "Thermal conductivity"].copy()
    cte_rows = df[df["Property"] == "Thermal expansion coefficient (CTE)"].copy()
    stab_rows = df[df["Property"] == "Phase stability temperature"].copy()

    # For k: prefer highest explicit temperature; if tied/missing, take minimum k (high-T value)
    k_rows["T_sort"] = k_rows["Parsed_T_C"].fillna(-1.0)
    k_best = (
        k_rows.sort_values(by=["Material ID", "T_sort", "Value"], ascending=[True, False, True])
        .drop_duplicates(subset=["Material ID"], keep="first")
        [["Material ID", "Composition / Formula", "Material class", "Structure / State", "Value", "Test conditions", "Parsed_T_C"]]
        .rename(columns={"Value": "k_W_mK", "Test conditions": "k_condition", "Parsed_T_C": "k_T_C"})
    )

    cte_best = (
        cte_rows.groupby("Material ID", as_index=False)
        .agg(CTE_1e6_K=("Value", "mean"), CTE_condition=("Test conditions", "first"))
    )

    stab_best = (
        stab_rows.groupby("Material ID", as_index=False)
        .agg(Phase_Stability_C=("Value", "max"))
    )

    merged = k_best.merge(cte_best, on="Material ID", how="inner")
    merged = merged.merge(stab_best, on="Material ID", how="left")
    merged["CTE_mismatch"] = np.abs(merged["CTE_1e6_K"] - TARGET_CTE)
    return merged.reset_index(drop=True)


def compute_weighted_sum_scores(k_vals: np.ndarray, cte_vals: np.ndarray,
                                weights: np.ndarray, target_cte: float = TARGET_CTE,
                                dtype=np.float64) -> tuple[np.ndarray, np.ndarray]:
    """
    Min-Max normalization + matrix-vector multiplication:
        s = X_norm @ w
    Both criteria are transformed so that higher normalized score = better TBC:
      - x1_norm = (k_max - k) / (k_max - k_min)
      - x2_norm = (mismatch_max - |CTE - target|) / (mismatch_max - mismatch_min)
    """
    k = np.asarray(k_vals, dtype=dtype)
    cte = np.asarray(cte_vals, dtype=dtype)
    w = np.asarray(weights, dtype=dtype)
    mismatch = np.abs(cte - dtype(target_cte))

    k_norm = (np.max(k) - k) / (np.max(k) - np.min(k))
    cte_norm = (np.max(mismatch) - mismatch) / (np.max(mismatch) - np.min(mismatch))

    X_norm = np.column_stack([k_norm, cte_norm])
    scores = X_norm @ w
    return scores, X_norm


def compute_topsis_scores(k_vals: np.ndarray, cte_vals: np.ndarray,
                          weights: np.ndarray, target_cte: float = TARGET_CTE) -> np.ndarray:
    """
    TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution):
      1. Vector normalization: r_ij = x_ij / ||x_j||_2
      2. Weighted matrix:      v_ij = w_j * r_ij
      3. Ideal best A+ (min k, min CTE mismatch) and ideal worst A- (max k, max mismatch)
      4. Euclidean distances d+ and d-
      5. Closeness coefficient C_i = d-_i / (d+_i + d-_i) in [0, 1]
    """
    k = np.asarray(k_vals, dtype=np.float64)
    mismatch = np.abs(np.asarray(cte_vals, dtype=np.float64) - target_cte)
    X = np.column_stack([k, mismatch])

    # Vector normalization
    col_norms = np.linalg.norm(X, axis=0)
    R = X / col_norms
    V = R * weights

    # Both k and CTE mismatch are cost criteria (smaller is better)
    ideal_best = np.min(V, axis=0)
    ideal_worst = np.max(V, axis=0)

    d_best = np.linalg.norm(V - ideal_best, axis=1)
    d_worst = np.linalg.norm(V - ideal_worst, axis=1)
    return d_worst / (d_best + d_worst)


def find_pareto_frontier(k_vals: np.ndarray, mismatch_vals: np.ndarray) -> np.ndarray:
    """
    Identify Pareto-optimal materials (minimizing both k and |CTE - target_CTE|).
    Returns a boolean mask where True indicates a non-dominated solution.
    """
    n = len(k_vals)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (k_vals[j] <= k_vals[i] and mismatch_vals[j] <= mismatch_vals[i]) and \
               (k_vals[j] < k_vals[i] or mismatch_vals[j] < mismatch_vals[i]):
                is_pareto[i] = False
                break
    return is_pareto


def monte_carlo_sensitivity(k_vals: np.ndarray, cte_vals: np.ndarray,
                            weights: np.ndarray, n_runs: int = MC_RUNS,
                            rel_sigma: float = REL_UNCERTAINTY,
                            seed: int = RANDOM_SEED) -> dict:
    """
    Monte Carlo error propagation under ±5% relative measurement uncertainty
    on both thermal conductivity and CTE.
    """
    rng = np.random.default_rng(seed)
    n_mat = len(k_vals)
    score_samples = np.zeros((n_runs, n_mat), dtype=np.float64)
    rank_samples = np.zeros((n_runs, n_mat), dtype=np.int32)

    for run in range(n_runs):
        k_pert = np.clip(k_vals * (1.0 + rng.normal(0.0, rel_sigma, size=n_mat)), 0.05, None)
        cte_pert = np.clip(cte_vals * (1.0 + rng.normal(0.0, rel_sigma, size=n_mat)), 0.5, None)
        s, _ = compute_weighted_sum_scores(k_pert, cte_pert, weights)
        score_samples[run] = s
        # Rank 1 = highest score
        order = np.argsort(-s)
        ranks = np.empty(n_mat, dtype=np.int32)
        ranks[order] = np.arange(1, n_mat + 1)
        rank_samples[run] = ranks

    return {
        "mean_score": np.mean(score_samples, axis=0),
        "std_score": np.std(score_samples, axis=0, ddof=1),
        "ci_low": np.percentile(score_samples, 2.5, axis=0),
        "ci_high": np.percentile(score_samples, 97.5, axis=0),
        "prob_rank1": np.mean(rank_samples == 1, axis=0) * 100.0,
        "prob_top3": np.mean(rank_samples <= 3, axis=0) * 100.0,
        "mean_rank": np.mean(rank_samples, axis=0),
    }


def floating_point_precision_experiment(k_vals: np.ndarray, cte_vals: np.ndarray, weights: np.ndarray) -> dict:
    """
    Evaluate numerical precision & rounding impact (float64 vs float32 vs 1-decimal rounding).
    """
    s64, _ = compute_weighted_sum_scores(k_vals, cte_vals, weights, dtype=np.float64)
    s32, _ = compute_weighted_sum_scores(k_vals, cte_vals, weights, dtype=np.float32)
    s_round1, _ = compute_weighted_sum_scores(np.round(k_vals, 1), np.round(cte_vals, 1), weights, dtype=np.float64)

    max_diff_f32 = float(np.max(np.abs(s64 - s32.astype(np.float64))))
    max_diff_r1 = float(np.max(np.abs(s64 - s_round1)))
    rank_changed_f32 = not np.array_equal(np.argsort(-s64), np.argsort(-s32))
    rank_changed_r1 = not np.array_equal(np.argsort(-s64), np.argsort(-s_round1))

    return {
        "max_abs_error_float32": max_diff_f32,
        "rank_changed_float32": rank_changed_f32,
        "max_abs_error_1dec_rounding": max_diff_r1,
        "rank_changed_1dec_rounding": rank_changed_r1,
    }


# =============================================================================
# MODULE 3: VISUALIZATIONS (Matplotlib)
# =============================================================================
def set_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E0",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "figure.dpi": 180,
    })


def plot_ashby_pareto(screen_df: pd.DataFrame, out_path: str = "fig1_ashby_pareto.png"):
    """Figure 1: Ashby-style TBC Screening Map (k vs CTE) with Pareto frontier & target window."""
    fig, ax = plt.subplots(figsize=(10.5, 6.6))

    # Target TBC window shaded rectangle
    rect = patches.Rectangle(
        (0.5, CTE_MIN_FILTER), MAX_K_FILTER - 0.5, CTE_MAX_FILTER - CTE_MIN_FILTER,
        linewidth=1.5, edgecolor="#2C7A7B", facecolor="#C6F6D5", alpha=0.35, zorder=1,
        label=f"Target TBC Window (k ≤ {MAX_K_FILTER}, CTE {CTE_MIN_FILTER}–{CTE_MAX_FILTER})"
    )
    ax.add_patch(rect)
    ax.axhline(TARGET_CTE, color="#2C7A7B", linestyle=":", linewidth=1.3, alpha=0.85,
               label=f"Target Superalloy CTE ({TARGET_CTE} ×10⁻⁶ K⁻¹)")

    # Palette by material class
    class_colors = {
        "High-entropy zirconate": "#1F4E79",
        "High-entropy hafnate": "#2C7A7B",
        "High-entropy cerate": "#D97706",
        "High-entropy titanate": "#7C3AED",
        "High-entropy aluminate": "#C53030",
        "Reference TBC (Conventional)": "#1A202C",
    }
    class_markers = {
        "High-entropy zirconate": "o",
        "High-entropy hafnate": "s",
        "High-entropy cerate": "^",
        "High-entropy titanate": "D",
        "High-entropy aluminate": "v",
        "Reference TBC (Conventional)": "*",
    }

    for mclass, grp in screen_df.groupby("Material class"):
        is_ref = mclass == "Reference TBC (Conventional)"
        ax.scatter(
            grp["k_W_mK"], grp["CTE_1e6_K"],
            c=class_colors.get(mclass, "#4A5568"),
            marker=class_markers.get(mclass, "o"),
            s=240 if is_ref else 95,
            edgecolors="white", linewidths=1.1,
            zorder=5 if is_ref else 4,
            label=mclass
        )

    # Highlight Pareto-optimal HEC candidates
    pareto_hec = screen_df[(screen_df["Pareto_Optimal"]) & (~screen_df["Is_Benchmark"])].sort_values("k_W_mK")
    ax.scatter(
        pareto_hec["k_W_mK"], pareto_hec["CTE_1e6_K"],
        facecolors="none", edgecolors="#E53E3E", s=220, linewidths=2.0, zorder=6,
        label="Pareto-Optimal HEC Candidates"
    )

    # Smart non-overlapping annotations
    offsets = {
        "HEC-TBC-003": (-18, -16),
        "HEC-TBC-006": (10, 7),
        "HEC-TBC-007": (10, -14),
        "HEC-TBC-008": (10, -12),
        "HEC-TBC-009": (10, 4),
        "HEC-TBC-012": (10, 7),
        "HEC-TBC-013": (-12, -16),
        "HEC-TBC-014": (-12, 10),
        "HEC-TBC-021": (10, 6),
        "HEC-TBC-023": (-25, 9),
        "HEC-TBC-024": (8, 7),
        "HEC-TBC-025": (-28, -15),
        "HEC-TBC-027": (10, -4),
        "REF-TBC-YSZ": (10, 6),
    }
    for _, row in screen_df.iterrows():
        mid = row["Material ID"]
        dx, dy = offsets.get(mid, (8, 6))
        label_txt = "7-8YSZ (Ref)" if mid == "REF-TBC-YSZ" else mid.replace("HEC-TBC-", "TBC-")
        ax.annotate(
            label_txt,
            (row["k_W_mK"], row["CTE_1e6_K"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if (row["Pareto_Optimal"] or row["Is_Benchmark"]) else "normal",
            color="#1A202C",
            arrowprops=dict(arrowstyle="-", color="#A0AEC0", lw=0.6) if abs(dx) > 15 or abs(dy) > 12 else None,
            zorder=7
        )

    ax.set_xlabel("Thermal Conductivity, k (W/(m·K))  [Lower is Better]")
    ax.set_ylabel("Thermal Expansion Coefficient, CTE (10⁻⁶ K⁻¹)  [Target ≈ 11.5]")
    ax.set_title("Ashby-Style TBC Screening Map & Pareto-Optimal Frontier")
    ax.set_xlim(0.55, 4.45)
    ax.set_ylim(6.3, 13.6)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.94, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_interpolation_and_regression(df: pd.DataFrame, interp_results: list[dict],
                                      qr_fit: dict, zhc_df: pd.DataFrame,
                                      out_path: str = "fig2_interpolation_kT.png"):
    """Figure 2: Multi-T k(T) Linear Interpolation (left) & QR Least-Squares Trend (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # Panel A: Multi-point k(T) interpolation
    colors = ["#1F4E79", "#2C7A7B", "#D97706", "#C53030"]
    for idx, item in enumerate(interp_results):
        T_pts = item["T_nodes"]
        k_pts = item["k_nodes"]
        T_grid = np.linspace(T_pts.min(), T_pts.max(), 100)
        k_grid = piecewise_linear_interp(T_pts, k_pts, T_grid)
        c = colors[idx % len(colors)]

        ax1.plot(T_grid, k_grid, "-", color=c, lw=2.0,
                 label=f"{item['Material ID']} (k@{int(T_INTERP_REF)}°C = {item['k_at_ref']:.2f})")
        ax1.scatter(T_pts, k_pts, color=c, s=55, edgecolors="white", zorder=5)
        ax1.scatter([T_INTERP_REF], [item["k_at_ref"]], color=c, marker="D", s=65,
                    edgecolors="black", linewidths=0.9, zorder=6)

    ax1.axvline(T_INTERP_REF, color="#4A5568", linestyle="--", lw=1.3,
                label=f"Reference T = {int(T_INTERP_REF)} °C")
    ax1.set_xlabel("Measurement Temperature, T (°C)")
    ax1.set_ylabel("Thermal Conductivity, k (W/(m·K))")
    ax1.set_title("A. Piecewise Linear Interpolation of k(T)")
    ax1.grid(True)
    ax1.legend(fontsize=8.2, loc="upper right")

    # Panel B: QR Least-Squares across Zirconates / Hafnates / Cerates
    T_all = zhc_df["Parsed_T_C"].values
    k_all = zhc_df["Value"].values
    T_line = np.linspace(0, 1550, 120)
    k_line = qr_fit["intercept"] + qr_fit["slope"] * T_line

    ax2.scatter(T_all, k_all, color="#2B6CB0", s=65, alpha=0.85, edgecolors="white",
                label="Measured HEC Zirconates/Hafnates/Cerates")
    ax2.plot(T_line, k_line, color="#C53030", lw=2.2,
             label=f"QR Least Squares: k(T) = {qr_fit['intercept']:.2f} {qr_fit['slope']:+.2e}·T\n"
                   f"(R² = {qr_fit['r2']:.3f}, RMSE = {qr_fit['rmse']:.2f} W/m·K)")
    ax2.axhline(2.40, color="#1A202C", linestyle=":", lw=1.4, label="7-8YSZ Benchmark at 1000 °C (2.40)")
    ax2.set_xlabel("Measurement Temperature, T (°C)")
    ax2.set_ylabel("Thermal Conductivity, k (W/(m·K))")
    ax2.set_title("B. QR Least-Squares Trend Across Fluorite/Pyrochlore HECs")
    ax2.set_ylim(0.4, 2.65)
    ax2.grid(True)
    ax2.legend(fontsize=8.2, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ranking_comparison(ranked_df: pd.DataFrame, out_path: str = "fig3_ranking_comparison.png"):
    """Figure 3: Weighted Sum vs TOPSIS Ranking with 95% Monte Carlo Error Bars."""
    df_plot = ranked_df.sort_values("WS_Score", ascending=True).copy()
    labels = [
        f"{r['Material ID']} ({r['Material class'].replace('High-entropy ', 'HE ').replace('Reference TBC (Conventional)', 'Ref YSZ')})"
        for _, r in df_plot.iterrows()
    ]
    y_pos = np.arange(len(df_plot))
    bar_h = 0.38

    fig, ax = plt.subplots(figsize=(11.0, 6.8))

    # Error bars for Weighted Sum (from Monte Carlo 95% CI)
    err_low = np.maximum(0.0, df_plot["WS_Score"].values - df_plot["MC_CI_Low"].values)
    err_high = np.maximum(0.0, df_plot["MC_CI_High"].values - df_plot["WS_Score"].values)

    ws_colors = ["#D97706" if is_b else "#1F4E79" for is_b in df_plot["Is_Benchmark"]]
    topsis_colors = ["#F6AD55" if is_b else "#2C7A7B" for is_b in df_plot["Is_Benchmark"]]

    ax.barh(y_pos + bar_h / 2, df_plot["WS_Score"], height=bar_h, color=ws_colors,
            xerr=[err_low, err_high], capsize=3, error_kw={"ecolor": "#4A5568", "lw": 1.0},
            label="Weighted Sum Score (w = [0.60, 0.40]) ± 95% MC CI")
    ax.barh(y_pos - bar_h / 2, df_plot["TOPSIS_Score"], height=bar_h, color=topsis_colors,
            alpha=0.88, label="TOPSIS Closeness Coefficient")

    # Vertical benchmark line for 7-8YSZ Weighted Sum score
    ysz_ws = float(df_plot.loc[df_plot["Is_Benchmark"], "WS_Score"].iloc[0])
    ax.axvline(ysz_ws, color="#C53030", linestyle="--", lw=1.4,
               label=f"7-8YSZ Benchmark Weighted Score ({ysz_ws:.3f})")

    for i, (_, row) in enumerate(df_plot.iterrows()):
        ax.text(max(row["WS_Score"], row["MC_CI_High"]) + 0.015, i + bar_h / 2,
                f"{row['WS_Score']:.3f}", va="center", fontsize=8.2, fontweight="bold", color="#1A202C")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("Composite Screening Score (0 = Worst, 1 = Ideal TBC)")
    ax.set_title("Multi-Criteria TBC Screening: Weighted Sum vs. TOPSIS Comparison")
    ax.set_xlim(0.0, 1.12)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_monte_carlo_stability(ranked_df: pd.DataFrame, out_path: str = "fig4_sensitivity_stability.png"):
    """Figure 4: Monte Carlo Rank Stability under ±5% Measurement Uncertainty."""
    hec_only = ranked_df[~ranked_df["Is_Benchmark"]].sort_values("Prob_Top3_pct", ascending=True).copy()
    y_pos = np.arange(len(hec_only))

    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    ax.barh(y_pos, hec_only["Prob_Top3_pct"], color="#2C7A7B", alpha=0.85,
            label="Probability of Ranking in Top-3 (%)")
    ax.barh(y_pos, hec_only["Prob_Rank1_pct"], color="#163047", alpha=0.95,
            label="Probability of Ranking #1 (%)")

    for i, (_, r) in enumerate(hec_only.iterrows()):
        if r["Prob_Top3_pct"] > 0.5:
            ax.text(r["Prob_Top3_pct"] + 1.2, i,
                    f"Top-3: {r['Prob_Top3_pct']:.1f}%  |  #1: {r['Prob_Rank1_pct']:.1f}%",
                    va="center", fontsize=8.3, color="#1A202C")

    labels = [f"{r['Material ID']}  (k={r['k_W_mK']:.2f}, CTE={r['CTE_1e6_K']:.2f})" for _, r in hec_only.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlabel(f"Rank Stability Probability over {MC_RUNS:,} Monte Carlo Trials (%)")
    ax.set_title(f"Error Analysis: Candidate Rank Stability Under ±{int(REL_UNCERTAINTY*100)}% Measurement Uncertainty")
    ax.set_xlim(0, 118)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.8)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN EXECUTION PIPELINE
# =============================================================================
def main():
    set_plot_style()
    print("=" * 72)
    print("HEC-TBC NUMERICAL SCREENING & VALIDATION PIPELINE")
    print("=" * 72)

    # 1. Load & Validate
    df, val_report = load_and_validate_database(INPUT_FILE, SHEET_NAME)
    print("\n[1] DATA VALIDATION REPORT")
    for k, v in val_report.items():
        print(f"  - {k}: {v}")

    # 2. Multi-Temperature Interpolation of k(T)
    print(f"\n[2] PIECEWISE LINEAR & LAGRANGE INTERPOLATION OF k(T) AT T_ref = {T_INTERP_REF:.0f} °C")
    k_pt_df = df[(df["Property"] == "Thermal conductivity") & (df["Parsed_T_C"].notna())].copy()
    multi_t_ids = k_pt_df.groupby("Material ID")["Parsed_T_C"].nunique()
    multi_t_ids = multi_t_ids[multi_t_ids >= 2].index.tolist()

    interp_results = []
    for mid in multi_t_ids:
        sub = k_pt_df[k_pt_df["Material ID"] == mid].sort_values("Parsed_T_C")
        T_nodes = sub["Parsed_T_C"].values
        k_nodes = sub["Value"].values
        k_lin = float(piecewise_linear_interp(T_nodes, k_nodes, [T_INTERP_REF])[0])
        k_lag = lagrange_interp(T_nodes, k_nodes, T_INTERP_REF)
        interp_results.append({
            "Material ID": mid,
            "Composition": sub["Composition / Formula"].iloc[0],
            "T_nodes": T_nodes,
            "k_nodes": k_nodes,
            "T_range_C": f"{T_nodes.min():.0f}–{T_nodes.max():.0f}",
            "k_at_ref": k_lin,
            "k_lagrange": k_lag,
            "abs_diff_lin_lag": abs(k_lin - k_lag),
        })
        print(f"  - {mid}: T={T_nodes.tolist()} °C, k={k_nodes.tolist()} => "
              f"k({T_INTERP_REF:.0f}°C) = {k_lin:.4f} W/(m·K) (|Lin - Lag| = {abs(k_lin - k_lag):.2e})")

    # 3. QR Least Squares Trend Across Fluorite/Pyrochlore HECs (Zirconates, Hafnates, Cerates)
    zhc_classes = ["High-entropy zirconate", "High-entropy hafnate", "High-entropy cerate"]
    zhc_df = k_pt_df[k_pt_df["Material class"].isin(zhc_classes)].copy()
    qr_fit = qr_least_squares_linear(zhc_df["Parsed_T_C"].values, zhc_df["Value"].values)
    print("\n[3] QR LEAST-SQUARES REGRESSION k(T) = beta_0 + beta_1 * T (Zirconates/Hafnates/Cerates)")
    print(f"  - N points: {len(zhc_df)}, beta_0 = {qr_fit['intercept']:.4f}, beta_1 = {qr_fit['slope']:.6e}")
    print(f"  - R² = {qr_fit['r2']:.4f}, RMSE = {qr_fit['rmse']:.4f} W/(m·K), cond(A) = {qr_fit['cond_A']:.2f}")

    # 4. Multi-Criteria Screening, Normalization, Ranking & Pareto Frontier
    screen_df = build_screening_matrix(df)
    screen_df["Is_Benchmark"] = screen_df["Material ID"] == "REF-TBC-YSZ"

    # Compute Weighted Sum & TOPSIS across all candidates with (k, CTE)
    k_arr = screen_df["k_W_mK"].values
    cte_arr = screen_df["CTE_1e6_K"].values
    ws_scores, X_norm = compute_weighted_sum_scores(k_arr, cte_arr, WEIGHTS)
    topsis_scores = compute_topsis_scores(k_arr, cte_arr, WEIGHTS)
    pareto_mask = find_pareto_frontier(k_arr, screen_df["CTE_mismatch"].values)

    screen_df["k_norm"] = X_norm[:, 0]
    screen_df["CTE_norm"] = X_norm[:, 1]
    screen_df["WS_Score"] = ws_scores
    screen_df["TOPSIS_Score"] = topsis_scores
    screen_df["Pareto_Optimal"] = pareto_mask
    screen_df["Passes_Target_Window"] = (
        (screen_df["k_W_mK"] <= MAX_K_FILTER) &
        (screen_df["CTE_1e6_K"] >= CTE_MIN_FILTER) &
        (screen_df["CTE_1e6_K"] <= CTE_MAX_FILTER)
    )

    # 5. Monte Carlo Error Analysis (HEC candidates + benchmark together for CI; HEC-only for Top-3 ranking stability)
    mc_all = monte_carlo_sensitivity(k_arr, cte_arr, WEIGHTS)
    screen_df["MC_Mean_Score"] = mc_all["mean_score"]
    screen_df["MC_Std_Score"] = mc_all["std_score"]
    screen_df["MC_CI_Low"] = mc_all["ci_low"]
    screen_df["MC_CI_High"] = mc_all["ci_high"]

    # HEC-only rank stability
    hec_mask = ~screen_df["Is_Benchmark"]
    mc_hec = monte_carlo_sensitivity(k_arr[hec_mask], cte_arr[hec_mask], WEIGHTS)
    screen_df["Prob_Rank1_pct"] = 0.0
    screen_df["Prob_Top3_pct"] = 0.0
    screen_df["MC_Mean_Rank_HEC"] = np.nan
    screen_df.loc[hec_mask, "Prob_Rank1_pct"] = mc_hec["prob_rank1"]
    screen_df.loc[hec_mask, "Prob_Top3_pct"] = mc_hec["prob_top3"]
    screen_df.loc[hec_mask, "MC_Mean_Rank_HEC"] = mc_hec["mean_rank"]

    # Rank columns
    screen_df["WS_Rank"] = screen_df["WS_Score"].rank(ascending=False, method="min").astype(int)
    screen_df["TOPSIS_Rank"] = screen_df["TOPSIS_Score"].rank(ascending=False, method="min").astype(int)
    screen_df = screen_df.sort_values("WS_Score", ascending=False).reset_index(drop=True)

    # Rank correlation between Weighted Sum and TOPSIS (Spearman rho)
    spearman_rho = float(screen_df["WS_Score"].corr(screen_df["TOPSIS_Score"], method="spearman"))

    # 6. Floating-Point Precision & Rounding Experiment
    fp_report = floating_point_precision_experiment(k_arr, cte_arr, WEIGHTS)
    print("\n[4] FLOATING-POINT & ROUNDING ERROR ANALYSIS")
    for k, v in fp_report.items():
        print(f"  - {k}: {v}")

    print(f"\n[5] RANKING RESULTS (Spearman rho between Weighted Sum & TOPSIS = {spearman_rho:.4f})")
    cols_show = ["WS_Rank", "TOPSIS_Rank", "Material ID", "Material class", "k_W_mK", "CTE_1e6_K",
                 "WS_Score", "TOPSIS_Score", "Pareto_Optimal", "Passes_Target_Window", "Prob_Top3_pct"]
    print(screen_df[cols_show].to_string(index=False))

    # 7. Generate Charts
    plot_ashby_pareto(screen_df, "fig1_ashby_pareto.png")
    plot_interpolation_and_regression(df, interp_results, qr_fit, zhc_df, "fig2_interpolation_kT.png")
    plot_ranking_comparison(screen_df, "fig3_ranking_comparison.png")
    plot_monte_carlo_stability(screen_df, "fig4_sensitivity_stability.png")
    print("\n[6] CHARTS SAVED: fig1_ashby_pareto.png, fig2_interpolation_kT.png, fig3_ranking_comparison.png, fig4_sensitivity_stability.png")

    # 8. Export Shortlist (CSV + Multi-Sheet Excel Report)
    shortlist_df = screen_df[(~screen_df["Is_Benchmark"]) & (screen_df["Passes_Target_Window"])].copy()
    shortlist_df.to_csv("HEC_TBC_Shortlist.csv", index=False)

    interp_df = pd.DataFrame([
        {
            "Material ID": r["Material ID"],
            "Composition": r["Composition"],
            "Measured T Range (°C)": r["T_range_C"],
            f"Interpolated k at {int(T_INTERP_REF)} °C (W/m·K)": round(r["k_at_ref"], 4),
            "Lagrange Check (W/m·K)": round(r["k_lagrange"], 4),
            "|Linear - Lagrange|": r["abs_diff_lin_lag"],
        }
        for r in interp_results
    ])

    with pd.ExcelWriter("HEC_TBC_Screening_Results.xlsx", engine="openpyxl") as writer:
        screen_df.to_excel(writer, sheet_name="Full Ranking", index=False)
        shortlist_df.to_excel(writer, sheet_name="Filtered Shortlist", index=False)
        interp_df.to_excel(writer, sheet_name="k(T) Interpolation", index=False)
        pd.DataFrame(list(val_report.items()), columns=["Validation Metric", "Result"]).to_excel(
            writer, sheet_name="Validation & Precision", index=False
        )

    print("[7] EXPORTED: HEC_TBC_Shortlist.csv, HEC_TBC_Screening_Results.xlsx")
    print("=" * 72)


if __name__ == "__main__":
    main()
