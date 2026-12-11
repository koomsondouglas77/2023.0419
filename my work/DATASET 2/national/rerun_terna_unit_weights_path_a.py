"""
rerun_terna_unit_weights_path_a.py
================================================================================
Path A Verification & Full Regeneration for TERNA Power-Outage Study (Dataset 2):
1. Audits all .py files in my work/DATASET 2/national/ to confirm zero normalized
   weights (1/(m-1)) exist anywhere in code.
2. Enforces uniform unit weights (w_ij = 1.0) explicitly across all Soft ML,
   Cascade-Star, Hybrid, and Cross-Cause CL regimes on Log1p_All4 + MinMax [0, 1]
   (K = 4, metric='squared_euclidean').
3. Explicitly audits and reconciles same-event ML vs. cross-cause CL conflict
   counts and regenerates all canonical TERNA tables for both 2022 and full
   (2008-2022) scopes:
- step2_unit_weight_benchmark_<scope>.csv
- step3_cluster_profiles_<scope>.csv
- step3_event_split_analysis_<scope>.csv
- step3_top_events_grouping_<scope>.csv
- step3_cross_cause_cl_feasibility_<scope>.csv
- step3_conflict_audit_<scope>.csv
================================================================================
"""

import argparse
import re
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler

# Ensure repo root is on sys.path so `from src.pccc import pccc` works from any cwd
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pccc import pccc  # noqa: E402

warnings.filterwarnings("ignore")

RANDOM_SEED = 24
K_CLUSTERS = 4
CORE_DT_THRESHOLD_SEC = 3600.0


# ==============================================================================
# 1. CODEBASE AUDIT FOR NORMALIZED WEIGHTS (PATH A COMPLIANCE)
# ==============================================================================
def audit_directory_for_normalized_weights(target_dir: Path) -> pd.DataFrame:
    """Scans all Python files in target_dir for 1/(m-1) or normalized weight patterns."""
    patterns = [
        re.compile(r"1\.?0?\s*/\s*\(\s*m\s*-\s*1\s*\)"),
        re.compile(r"normali[sz]ed[_\s]*weight", re.IGNORECASE),
        re.compile(r"1\.?0?\s*/\s*\(\s*len\([^)]+\)\s*-\s*1\s*\)"),
    ]
    findings = []
    for py_file in sorted(target_dir.glob("*.py")):
        if py_file.name == Path(__file__).name:
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for pat in patterns:
                if pat.search(line):
                    findings.append(
                        {
                            "file": py_file.name,
                            "line": line_no,
                            "code_snippet": line.strip(),
                        }
                    )
    return pd.DataFrame(findings)


# ==============================================================================
# 2. DATA LOADING & FEATURE PREPROCESSING (Log1p_All4 + MinMax [0, 1])
# ==============================================================================
def signed_log1p(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    return np.sign(arr) * np.log1p(np.abs(arr))


def _norm_col_name(name: str) -> str:
    """Collapse embedded Excel line breaks (\r\n, \n), tabs, and extra spaces."""
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def pick_col(df: pd.DataFrame, candidates, required: bool = True):
    """
    Safely match a DataFrame column against candidate names, normalizing embedded
    line breaks (e.g. 'Source main voltage of\\r\\npower outage (kV)') and whitespace.
    """
    cols_norm = {_norm_col_name(c): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        norm_cand = _norm_col_name(cand)
        if norm_cand in cols_norm:
            return cols_norm[norm_cand]
    if required:
        raise KeyError(
            f"Could not find any of {candidates} in columns: "
            f"{[_norm_col_name(c) for c in df.columns]}"
        )
    return None


def to_clean_numeric(series: pd.Series) -> np.ndarray:
    """Safely parse numeric columns (handles comma decimals and blanks)."""
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        cleaned = series.astype(str).str.strip().str.replace(",", ".", regex=False)
        vals = pd.to_numeric(cleaned, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)


def load_terna_scope(scope: str):
    """Loads final_event_id_mapped.csv (or event_id_mapping.csv) for 2022 or full."""
    primary = SCRIPT_DIR / "final_event_id_mapped.csv"
    fallback = SCRIPT_DIR / "event_id_mapping.csv"
    csv_path = primary if primary.exists() else fallback
    if not csv_path.exists():
        raise FileNotFoundError(f"Neither {primary} nor {fallback} found.")

    df = pd.read_csv(csv_path)

    col_event = pick_col(df, ["Unique Event Identifier", "Unique_Event_Identifier", "event_id"])
    col_pi = pick_col(df, ["PI (MW) | Iterrupted Power (MW)", "PI (MW)", "PI_MW"])
    col_dur = pick_col(df, ["DurationSec", "Duration_Sec", "Duration"])
    col_eng = pick_col(df, ["EnergyLoss(MWh)", "EnergyLoss_MWh", "Energy_Loss_MWh"])
    col_kv = pick_col(
        df,
        [
            "Source main voltage of power outage (kV)",
            "Voltage (kV)",
            "Voltage_kV",
            "source_voltage_kv",
        ],
    )
    col_cause = pick_col(df, ["Main Cause", "Main_Cause", "Cause"])
    col_type = pick_col(df, ["Type", "Type_clean", "Event_Type"])

    # Optional Year and Timestamp columns (resolved with whitespace normalization)
    col_year = pick_col(df, ["Year", "year"], required=False)
    col_ts = pick_col(df, ["Timestamp", "Start_Time", "Date", "StartTime"], required=False)

    if scope == "2022":
        if col_year is not None:
            df = df[pd.to_numeric(df[col_year], errors="coerce") == 2022].copy()
        else:
            df = df[df[col_event].astype(str).str.strip().str.startswith("2022")].copy()

    df = df.reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"No rows found for scope='{scope}' in {csv_path}.")

    # Extract/compute Log1p_All4 features
    pi_vals = to_clean_numeric(df[col_pi])
    dur_vals = to_clean_numeric(df[col_dur])
    eng_vals = to_clean_numeric(df[col_eng])
    kv_vals = to_clean_numeric(df[col_kv])

    log_cols = [
        "pi_mw_log1p",
        "duration_sec_log1p",
        "energy_loss_mwh_log1p",
        "source_voltage_kv_log1p",
    ]
    resolved_log_cols = [pick_col(df, [c], required=False) for c in log_cols]
    if all(c is not None for c in resolved_log_cols):
        X_log = np.column_stack([to_clean_numeric(df[c]) for c in resolved_log_cols])
    else:
        X_log = np.column_stack(
            [
                signed_log1p(pi_vals),
                signed_log1p(dur_vals),
                signed_log1p(eng_vals),
                signed_log1p(kv_vals),
            ]
        )

    X_log = np.nan_to_num(X_log, nan=0.0, posinf=0.0, neginf=0.0)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_log)

    # Parse timestamps in exact seconds (resolution-safe across pandas 2.x dtypes)
    if col_ts is not None:
        ts_parsed = pd.to_datetime(df[col_ts], errors="coerce")
        if getattr(ts_parsed.dt, "tz", None) is not None:
            ts_parsed = ts_parsed.dt.tz_localize(None)
        ts_sec = ((ts_parsed - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(
            dtype=float
        )
    else:
        ts_sec = np.full(len(df), np.nan)

    meta = pd.DataFrame(
        {
            "row_idx": np.arange(len(df)),
            "event_id": df[col_event].astype(str).str.strip(),
            "cause": df[col_cause].fillna("Unknown").astype(str).str.strip(),
            "type_clean": df[col_type].fillna("Single").astype(str).str.strip(),
            "pi_mw": pi_vals,
            "dur_sec": dur_vals,
            "energy_mwh": eng_vals,
            "voltage_kv": kv_vals,
            "ts_sec": ts_sec,
        }
    )
    return X_scaled, meta


# ==============================================================================
# 3. UNIT-WEIGHT CONSTRAINT BUILDERS & CONFLICT AUDIT (PATH A: w_ij = 1.0)
# ==============================================================================
def build_unit_weight_constraints(meta: pd.DataFrame):
    """
    Constructs all pairwise topologies using strict unit weights (w_ij = 1.0)
    and audits exact cross-cause conflict counts.
    """
    clique_pairs = []
    star_pairs = []
    hybrid_core_ml = []
    hybrid_soft_clique = []
    hybrid_soft_star = []
    cross_cause_cl_pairs = []

    n_multi_events = 0
    n_homo_events = 0
    n_mixed_events = 0
    n_cascade_events = 0

    for eid, grp in meta.groupby("event_id", sort=False):
        m = len(grp)
        if m < 2:
            continue

        n_multi_events += 1
        causes = grp["cause"].values
        distinct_causes = set(causes)
        if len(distinct_causes) == 1:
            n_homo_events += 1
        else:
            n_mixed_events += 1

        if any("cascade" in str(t).lower() for t in grp["type_clean"].values):
            n_cascade_events += 1

        # Order rows chronologically (or by original index if timestamps missing)
        if not np.all(np.isnan(grp["ts_sec"].values)):
            grp_ord = grp.sort_values(by=["ts_sec", "row_idx"], na_position="last")
        else:
            grp_ord = grp.sort_values(by=["row_idx"])

        idxs = grp_ord["row_idx"].values
        c_ord = grp_ord["cause"].values
        t_ord = grp_ord["ts_sec"].values

        # Complete Clique pairs (all m*(m-1)/2 pairs, unit weight w_ij = 1.0)
        for a, b in combinations(range(m), 2):
            u, v = int(idxs[a]), int(idxs[b])
            pair = [min(u, v), max(u, v)]
            clique_pairs.append(pair)

            same_cause = c_ord[a] == c_ord[b]
            if not same_cause:
                cross_cause_cl_pairs.append(pair)

            dt_ok = False
            if not np.isnan(t_ord[a]) and not np.isnan(t_ord[b]):
                dt_ok = abs(t_ord[b] - t_ord[a]) <= CORE_DT_THRESHOLD_SEC

            if same_cause and dt_ok:
                hybrid_core_ml.append(pair)
            else:
                hybrid_soft_clique.append(pair)

        # Cascade-Star pairs (hub idxs[0] to spokes idxs[1..m-1], unit weight w_ij = 1.0)
        hub = int(idxs[0])
        for b in range(1, m):
            spoke = int(idxs[b])
            pair = [min(hub, spoke), max(hub, spoke)]
            star_pairs.append(pair)

            same_cause = c_ord[0] == c_ord[b]
            dt_ok = False
            if not np.isnan(t_ord[0]) and not np.isnan(t_ord[b]):
                dt_ok = abs(t_ord[b] - t_ord[0]) <= CORE_DT_THRESHOLD_SEC

            if not (same_cause and dt_ok):
                hybrid_soft_star.append(pair)

    # Check exact set overlap between same-event Clique ML and cross-cause CL
    clique_set = {tuple(p) for p in clique_pairs}
    conflict_set = {tuple(p) for p in cross_cause_cl_pairs}
    overlap_count = len(clique_set.intersection(conflict_set))

    audit = {
        "n_rows": len(meta),
        "n_unique_events": int(meta["event_id"].nunique()),
        "n_multi_row_events": n_multi_events,
        "n_homogeneous_events": n_homo_events,
        "n_mixed_cause_events": n_mixed_events,
        "n_cascade_events": n_cascade_events,
        "n_clique_pairs": len(clique_pairs),
        "n_star_pairs": len(star_pairs),
        "n_hybrid_core_ml": len(hybrid_core_ml),
        "n_hybrid_soft_clique": len(hybrid_soft_clique),
        "n_hybrid_soft_star": len(hybrid_soft_star),
        "n_cross_cause_conflict_pairs": len(cross_cause_cl_pairs),
        "exact_sml_scl_overlap_when_100pct_cl_injected": overlap_count,
        "weight_scheme": "Path_A_Unit_Weights (w_ij = 1.0)",
    }

    constraints = {
        "clique_pairs": clique_pairs,
        "star_pairs": star_pairs,
        "hybrid_core_ml": hybrid_core_ml,
        "hybrid_soft_clique": hybrid_soft_clique,
        "hybrid_soft_star": hybrid_soft_star,
        "cross_cause_cl_pairs": cross_cause_cl_pairs,
    }
    return constraints, audit


# ==============================================================================
# 4. SOLVER & EVALUATION HELPERS
# ==============================================================================
def compute_sse(X: np.ndarray, labels: np.ndarray) -> float:
    sse = 0.0
    for c in np.unique(labels):
        pts = X[labels == c]
        if len(pts) > 0:
            mu = pts.mean(axis=0)
            sse += float(np.sum((pts - mu) ** 2))
    return float(sse)


def safe_cluster_metrics(X: np.ndarray, labels: np.ndarray) -> tuple:
    """Computes Silhouette and Davies-Bouldin safely even if <2 clusters are active."""
    n_unique = len(np.unique(labels))
    if n_unique < 2 or n_unique >= len(labels):
        return np.nan, np.nan
    return float(silhouette_score(X, labels)), float(davies_bouldin_score(X, labels))


def pair_satisfaction_pct(pairs, labels: np.ndarray, expected_same: bool = True) -> tuple:
    if not pairs:
        return 0, 100.0
    vio = 0
    for u, v in pairs:
        same = labels[u] == labels[v]
        if expected_same and not same:
            vio += 1
        elif not expected_same and same:
            vio += 1
    sat_pct = 100.0 * (1.0 - vio / len(pairs))
    return int(vio), float(sat_pct)


def canonicalize_clusters(labels: np.ndarray, energy_mwh: np.ndarray) -> np.ndarray:
    """Orders cluster IDs 0..K-1 by ascending median EnergyLoss(MWh)."""
    df_tmp = pd.DataFrame({"c": labels, "e": energy_mwh})
    med = df_tmp.groupby("c")["e"].median().sort_values(ascending=True)
    mapping = {old_c: new_c for new_c, old_c in enumerate(med.index)}
    return np.array([mapping[c] for c in labels], dtype=int)


def run_terna_pccc(
    X: np.ndarray,
    ml=None,
    cl=None,
    sml=None,
    scl=None,
    lam_sml: float = 0.0,
    lam_scl: float = 0.0,
):
    """
    Runs PCCC with explicit metric='squared_euclidean' and strict unit weights
    (w_ij = 1.0 scaled by dimensionless lambda).
    """
    ml_arg = ml if ml else None
    cl_arg = cl if cl else None
    sml_arg = sml if (sml and lam_sml > 0.0) else None
    scl_arg = scl if (scl and lam_scl > 0.0) else None

    # Path A: Uniform unit edge weight w_ij = 1.0 -> effective weight = 1.0 * lambda
    sml_w = list(np.full(len(sml_arg), float(lam_sml))) if sml_arg else None
    scl_w = list(np.full(len(scl_arg), float(lam_scl))) if scl_arg else None

    t0 = time.perf_counter()
    try:
        out = pccc(
            X,
            K_CLUSTERS,
            ml=ml_arg,
            cl=cl_arg,
            sml=sml_arg,
            scl=scl_arg,
            sml_weights=sml_w,
            scl_weights=scl_w,
            metric="squared_euclidean",
            cluster_repositioning="none",
            dynamic_n_neighbors="none",
            random_state=RANDOM_SEED,
            log_flag=True,
        )
        rt = time.perf_counter() - t0
    except Exception as exc:
        return {
            "status": f"INFEASIBLE ({type(exc).__name__})",
            "labels": None,
            "time_s": time.perf_counter() - t0,
        }

    if out is None or "labels" not in out or out["labels"] is None:
        return {"status": "INFEASIBLE", "labels": None, "time_s": rt}

    labels = np.asarray(out["labels"], dtype=int)
    if len(labels) != X.shape[0] or np.any(labels < 0):
        return {"status": "INFEASIBLE", "labels": None, "time_s": rt}

    if ml_arg:
        v_ml, _ = pair_satisfaction_pct(ml_arg, labels, True)
        if v_ml > 0:
            return {"status": "INFEASIBLE", "labels": None, "time_s": rt}
    if cl_arg:
        v_cl, _ = pair_satisfaction_pct(cl_arg, labels, False)
        if v_cl > 0:
            return {"status": "INFEASIBLE", "labels": None, "time_s": rt}

    internal_rt = float(out.get("log", {}).get("total_runtime", rt))
    return {"status": "OPTIMAL", "labels": labels, "time_s": internal_rt}


# ==============================================================================
# 5. EXECUTE FULL UNIT-WEIGHT BENCHMARK & TABLE REGENERATION FOR A SCOPE
# ==============================================================================
def run_scope(scope: str):
    print("\n" + "=" * 95)
    print(f"RUNNING TERNA PATH A (UNIT WEIGHTS w_ij = 1.0) | SCOPE = {scope.upper()}")
    print("=" * 95)

    X, meta = load_terna_scope(scope)
    constraints, audit = build_unit_weight_constraints(meta)

    df_audit = pd.DataFrame([audit])
    df_audit.to_csv(SCRIPT_DIR / f"step3_conflict_audit_{scope}.csv", index=False)
    print("[+] Conflict & Topology Audit:")
    for k_a, v_a in audit.items():
        print(f"    - {k_a}: {v_a}")

    clique_pairs = constraints["clique_pairs"]
    star_pairs = constraints["star_pairs"]
    hybrid_core_ml = constraints["hybrid_core_ml"]
    hybrid_soft_clique = constraints["hybrid_soft_clique"]
    hybrid_soft_star = constraints["hybrid_soft_star"]
    cross_cause_cl = constraints["cross_cause_cl_pairs"]

    # Define lambda sweep & regimes
    if scope == "2022":
        regimes = [
            ("0_Unconstrained", 0.0, None, None, None, 0.0),
            ("2a_Soft_ML_Clique", 0.50, None, None, clique_pairs, 0.50),
            ("2a_Soft_ML_Clique", 1.00, None, None, clique_pairs, 1.00),
            ("2a_Soft_ML_Clique", 2.50, None, None, clique_pairs, 2.50),
            ("2b_Soft_ML_CascadeStar", 2.50, None, None, star_pairs, 2.50),
            ("3a_Hybrid_HardCore_SoftClique", 2.50, hybrid_core_ml, None, hybrid_soft_clique, 2.50),
            ("1a_Hard_ML_Clique", np.inf, clique_pairs, None, None, 0.0),
        ]
    else:
        regimes = [
            ("0_Unconstrained", 0.0, None, None, None, 0.0),
            ("2a_Soft_ML_Clique", 0.25, None, None, clique_pairs, 0.25),
            ("2a_Soft_ML_Clique", 0.50, None, None, clique_pairs, 0.50),
            ("2a_Soft_ML_Clique", 1.00, None, None, clique_pairs, 1.00),
            ("2a_Soft_ML_Clique", 2.50, None, None, clique_pairs, 2.50),
            ("2a_Soft_ML_Clique", 5.00, None, None, clique_pairs, 5.00),
            ("2a_Soft_ML_Clique", 10.00, None, None, clique_pairs, 10.00),
            ("2a_Soft_ML_Clique", 25.00, None, None, clique_pairs, 25.00),
            ("2b_Soft_ML_CascadeStar", 2.50, None, None, star_pairs, 2.50),
            ("3a_Hybrid_HardCore_SoftClique", 2.50, hybrid_core_ml, None, hybrid_soft_clique, 2.50),
            ("3b_Hybrid_HardCore_SoftStar", 2.50, hybrid_core_ml, None, hybrid_soft_star, 2.50),
            ("1a_Hard_ML_Clique", np.inf, clique_pairs, None, None, 0.0),
        ]

    bench_rows = []
    stored_labels = {}
    base_sse = None

    for reg_name, lam_disp, ml_r, cl_r, sml_r, lam_val in regimes:
        res = run_terna_pccc(X, ml=ml_r, cl=cl_r, sml=sml_r, lam_sml=lam_val)
        tag = f"{reg_name}_lam{lam_disp}" if np.isfinite(lam_disp) and lam_disp > 0 else reg_name

        if res["status"] == "OPTIMAL" and res["labels"] is not None:
            lbl_canon = canonicalize_clusters(res["labels"], meta["energy_mwh"].values)
            sse = compute_sse(X, lbl_canon)
            if base_sse is None:
                base_sse = sse
            delta_sse_pct = 100.0 * (sse - base_sse) / base_sse
            _, clique_sat = pair_satisfaction_pct(clique_pairs, lbl_canon, True)
            _, star_sat = pair_satisfaction_pct(star_pairs, lbl_canon, True)
            sil, dbi = safe_cluster_metrics(X, lbl_canon)
            stored_labels[tag] = lbl_canon

            bench_rows.append(
                {
                    "scope": scope,
                    "regime": reg_name,
                    "lambda": lam_disp,
                    "weight_rule": "unit_1.0",
                    "status": res["status"],
                    "sse": round(sse, 4),
                    "delta_sse_pct": round(delta_sse_pct, 2),
                    "clique_sat_pct": round(clique_sat, 2),
                    "star_sat_pct": round(star_sat, 2),
                    "sil": round(sil, 4) if not np.isnan(sil) else np.nan,
                    "dbi": round(dbi, 4) if not np.isnan(dbi) else np.nan,
                    "time_s": round(res["time_s"], 2),
                }
            )
            print(
                f"  [{reg_name:30s} | lam={str(lam_disp):5s}] "
                f"SSE={sse:8.2f} ({delta_sse_pct:+6.2f}%) | "
                f"CliqueSat={clique_sat:6.2f}% | StarSat={star_sat:6.2f}% | Time={res['time_s']:.2f}s"
            )
        else:
            stored_labels[tag] = None
            bench_rows.append(
                {
                    "scope": scope,
                    "regime": reg_name,
                    "lambda": lam_disp,
                    "weight_rule": "unit_1.0",
                    "status": res["status"],
                    "sse": np.nan,
                    "delta_sse_pct": np.nan,
                    "clique_sat_pct": np.nan,
                    "star_sat_pct": np.nan,
                    "sil": np.nan,
                    "dbi": np.nan,
                    "time_s": round(res["time_s"], 2),
                }
            )
            print(
                f"  [{reg_name:30s} | lam={str(lam_disp):5s}] "
                f"STATUS={res['status']} | Time={res['time_s']:.2f}s"
            )

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(SCRIPT_DIR / f"step2_unit_weight_benchmark_{scope}.csv", index=False)

    # --------------------------------------------------------------------------
    # Generate Step 3 Cluster Profiles, Event Split Analysis, and Top Events
    # --------------------------------------------------------------------------
    profile_regimes = [
        "0_Unconstrained",
        "2a_Soft_ML_Clique_lam1.0",
        "2a_Soft_ML_Clique_lam2.5",
        "2b_Soft_ML_CascadeStar_lam2.5",
        "3a_Hybrid_HardCore_SoftClique_lam2.5",
        "1a_Hard_ML_Clique",
    ]

    prof_rows = []
    split_rows = []
    for preg in profile_regimes:
        lbl = stored_labels.get(preg)
        if lbl is None:
            continue

        df_tmp = meta.copy()
        df_tmp["cluster"] = lbl

        for cid in range(K_CLUSTERS):
            sub_c = df_tmp[df_tmp["cluster"] == cid]
            n_r = len(sub_c)
            top_c = sub_c["cause"].value_counts()
            top_cause_name = top_c.index[0] if len(top_c) > 0 else "N/A"
            top_cause_pct = 100.0 * top_c.iloc[0] / n_r if n_r > 0 else 0.0

            prof_rows.append(
                {
                    "regime": preg,
                    "cluster_id": cid,
                    "n_rows": n_r,
                    "pct_rows": round(100.0 * n_r / len(df_tmp), 2),
                    "n_unique_events": int(sub_c["event_id"].nunique()),
                    "median_pi_mw": round(float(sub_c["pi_mw"].median()), 3) if n_r > 0 else np.nan,
                    "mean_pi_mw": round(float(sub_c["pi_mw"].mean()), 3) if n_r > 0 else np.nan,
                    "median_dur_sec": round(float(sub_c["dur_sec"].median()), 1) if n_r > 0 else np.nan,
                    "median_dur_hr": round(float(sub_c["dur_sec"].median() / 3600.0), 3)
                    if n_r > 0
                    else np.nan,
                    "median_energy_mwh": round(float(sub_c["energy_mwh"].median()), 4)
                    if n_r > 0
                    else np.nan,
                    "mean_energy_mwh": round(float(sub_c["energy_mwh"].mean()), 3)
                    if n_r > 0
                    else np.nan,
                    "median_voltage_kv": round(float(sub_c["voltage_kv"].median()), 1)
                    if n_r > 0
                    else np.nan,
                    "top_cause": top_cause_name,
                    "top_cause_pct": round(top_cause_pct, 2),
                }
            )

        # Event split audit across multi-row events
        ev_stats = []
        for eid, grp_e in df_tmp.groupby("event_id", sort=False):
            if len(grp_e) < 2:
                continue
            n_clust_used = grp_e["cluster"].nunique()
            is_mixed = grp_e["cause"].nunique() > 1
            is_casc = any("cascade" in str(t).lower() for t in grp_e["type_clean"].values)
            ev_stats.append((n_clust_used == 1, is_mixed, is_casc))

        df_ev = pd.DataFrame(ev_stats, columns=["intact", "mixed", "cascade"])
        subsets = [
            ("All_MultiRow_Events", df_ev),
            ("Homogeneous_Cause_Events", df_ev[~df_ev["mixed"]]),
            ("Mixed_Cause_Events", df_ev[df_ev["mixed"]]),
            ("Cascade_Events", df_ev[df_ev["cascade"]]),
        ]
        for sub_name, sub_df in subsets:
            n_e = len(sub_df)
            n_int = int(sub_df["intact"].sum()) if n_e > 0 else 0
            n_spl = n_e - n_int
            split_rows.append(
                {
                    "regime": preg,
                    "event_subset": sub_name,
                    "n_events": n_e,
                    "n_intact_events": n_int,
                    "n_split_events": n_spl,
                    "pct_intact": round(100.0 * n_int / n_e, 2) if n_e > 0 else 0.0,
                    "pct_split": round(100.0 * n_spl / n_e, 2) if n_e > 0 else 0.0,
                }
            )

    pd.DataFrame(prof_rows).to_csv(SCRIPT_DIR / f"step3_cluster_profiles_{scope}.csv", index=False)
    pd.DataFrame(split_rows).to_csv(SCRIPT_DIR / f"step3_event_split_analysis_{scope}.csv", index=False)

    # Top 10 largest multi-row events
    ev_sizes = (
        meta.groupby("event_id")
        .agg(
            m_rows=("row_idx", "count"),
            n_distinct_causes=("cause", "nunique"),
            causes=("cause", lambda s: "; ".join(sorted(set(s)))),
            tot_energy_mwh=("energy_mwh", "sum"),
        )
        .reset_index()
        .sort_values(by=["m_rows", "tot_energy_mwh"], ascending=[False, False])
        .head(10)
    )
    top_rows = []
    for _, erow in ev_sizes.iterrows():
        eid = erow["event_id"]
        mask = (meta["event_id"] == eid).values
        rec = {
            "event_id": eid,
            "m_rows": int(erow["m_rows"]),
            "n_distinct_causes": int(erow["n_distinct_causes"]),
            "causes": erow["causes"],
            "tot_energy_mwh": round(float(erow["tot_energy_mwh"]), 2),
        }
        for preg in profile_regimes:
            lbl = stored_labels.get(preg)
            if lbl is None:
                rec[f"{preg}_C0_C1_C2_C3"] = "INFEASIBLE"
            else:
                c_sub = lbl[mask]
                counts = [int(np.sum(c_sub == cid)) for cid in range(K_CLUSTERS)]
                rec[f"{preg}_C0_C1_C2_C3"] = "/".join(map(str, counts))
        top_rows.append(rec)
    pd.DataFrame(top_rows).to_csv(SCRIPT_DIR / f"step3_top_events_grouping_{scope}.csv", index=False)

    # --------------------------------------------------------------------------
    # Cross-Cause Cannot-Link Feasibility Sweep (Unit Weights w_ij = 1.0)
    # --------------------------------------------------------------------------
    rng = np.random.default_rng(RANDOM_SEED)
    perm_idx = rng.permutation(len(cross_cause_cl))
    cross_cause_shuffled = [cross_cause_cl[i] for i in perm_idx]

    inject_pcts = [0, 1, 5, 10, 25, 100]
    feas_rows = []
    for pct in inject_pcts:
        n_inj = int(np.ceil(len(cross_cause_shuffled) * (pct / 100.0))) if pct > 0 else 0
        cl_subset = cross_cause_shuffled[:n_inj]

        # Setting A: Hard ML + Hard Cause-CL
        r_hard = run_terna_pccc(X, ml=clique_pairs, cl=cl_subset)
        if r_hard["status"] == "OPTIMAL" and r_hard["labels"] is not None:
            lbl_h = canonicalize_clusters(r_hard["labels"], meta["energy_mwh"].values)
            sse_h = compute_sse(X, lbl_h)
            dsse_h = 100.0 * (sse_h - base_sse) / base_sse
            v_ml_h, s_ml_h = pair_satisfaction_pct(clique_pairs, lbl_h, True)
            v_cl_h, s_cl_h = pair_satisfaction_pct(cl_subset, lbl_h, False)
            sil_h, dbi_h = safe_cluster_metrics(X, lbl_h)
        else:
            sse_h, dsse_h, v_ml_h, s_ml_h, v_cl_h, s_cl_h, sil_h, dbi_h = (
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            )

        feas_rows.append(
            {
                "cl_inject_pct": pct,
                "n_cross_cause_cl": n_inj,
                "setting": "Hard_ML_plus_Hard_CauseCL",
                "status": r_hard["status"],
                "sse": round(sse_h, 4) if not np.isnan(sse_h) else np.nan,
                "delta_sse_pct": round(dsse_h, 2) if not np.isnan(dsse_h) else np.nan,
                "clique_vio": v_ml_h,
                "clique_sat_pct": round(s_ml_h, 2) if not np.isnan(s_ml_h) else np.nan,
                "cl_vio": v_cl_h,
                "cl_sat_pct": round(s_cl_h, 2) if not np.isnan(s_cl_h) else np.nan,
                "sil": round(sil_h, 4) if not np.isnan(sil_h) else np.nan,
                "dbi": round(dbi_h, 4) if not np.isnan(dbi_h) else np.nan,
                "time_s": round(r_hard["time_s"], 2),
            }
        )

        # Setting B: Soft ML + Soft Cause-CL (Unit Weights w_ij = 1.0, lambda = 2.5)
        r_soft = run_terna_pccc(
            X, sml=clique_pairs, scl=cl_subset, lam_sml=2.50, lam_scl=2.50
        )
        if r_soft["status"] == "OPTIMAL" and r_soft["labels"] is not None:
            lbl_s = canonicalize_clusters(r_soft["labels"], meta["energy_mwh"].values)
            sse_s = compute_sse(X, lbl_s)
            dsse_s = 100.0 * (sse_s - base_sse) / base_sse
            v_ml_s, s_ml_s = pair_satisfaction_pct(clique_pairs, lbl_s, True)
            v_cl_s, s_cl_s = pair_satisfaction_pct(cl_subset, lbl_s, False)
            sil_s, dbi_s = safe_cluster_metrics(X, lbl_s)
        else:
            sse_s, dsse_s, v_ml_s, s_ml_s, v_cl_s, s_cl_s, sil_s, dbi_s = (
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            )

        feas_rows.append(
            {
                "cl_inject_pct": pct,
                "n_cross_cause_cl": n_inj,
                "setting": "Soft_ML_plus_Soft_CauseCL_lam2.5_unit1.0",
                "status": r_soft["status"],
                "sse": round(sse_s, 4) if not np.isnan(sse_s) else np.nan,
                "delta_sse_pct": round(dsse_s, 2) if not np.isnan(dsse_s) else np.nan,
                "clique_vio": v_ml_s,
                "clique_sat_pct": round(s_ml_s, 2) if not np.isnan(s_ml_s) else np.nan,
                "cl_vio": v_cl_s,
                "cl_sat_pct": round(s_cl_s, 2) if not np.isnan(s_cl_s) else np.nan,
                "sil": round(sil_s, 4) if not np.isnan(sil_s) else np.nan,
                "dbi": round(dbi_s, 4) if not np.isnan(dbi_s) else np.nan,
                "time_s": round(r_soft["time_s"], 2),
            }
        )

    df_feas = pd.DataFrame(feas_rows)
    df_feas.to_csv(SCRIPT_DIR / f"step3_cross_cause_cl_feasibility_{scope}.csv", index=False)
    print(f"\n[+] Cross-Cause CL Feasibility Sweep ({scope}, Unit Weights w_ij = 1.0):")
    print(df_feas.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Path A Unit-Weight TERNA Verification Runner")
    parser.add_argument(
        "--scope",
        choices=["2022", "full", "both"],
        default="both",
        help="Dataset scope to run (default: both 2022 and full)",
    )
    args = parser.parse_args()

    print("=" * 95)
    print("STEP 0: AUDITING EXISTING TERNA SCRIPTS FOR NORMALIZED WEIGHTS (1/(m-1))")
    print("=" * 95)
    df_code_audit = audit_directory_for_normalized_weights(SCRIPT_DIR)
    if df_code_audit.empty:
        print("[OK] Zero normalized weight expressions (1/(m-1)) found in existing scripts.")
    else:
        print("[!] Found normalized weight references in existing scripts:")
        print(df_code_audit.to_string(index=False))
        df_code_audit.to_csv(SCRIPT_DIR / "audit_normalized_weight_occurrences.csv", index=False)

    scopes = ["2022", "full"] if args.scope == "both" else [args.scope]
    for sc in scopes:
        run_scope(sc)

    print("\n" + "=" * 95)
    print(f"[+] ALL PATH A UNIT-WEIGHT TERNA TABLES SAVED TO: {SCRIPT_DIR}")
    print("=" * 95)


if __name__ == "__main__":
    main()