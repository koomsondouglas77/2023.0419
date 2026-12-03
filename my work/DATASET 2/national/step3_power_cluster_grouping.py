"""
Step 3: Power-Outage Cluster Profiles, Event Grouping & Cross-Cause Feasibility Sweep
======================================================================================
Answers James's case-study questions on `final_event_id_mapped.csv` using the optimal
`Log1p_All4` + `MinMax [0, 1]` representation (K = 4):
  1. Cluster Profiles (`step3_cluster_profiles_<scope>.csv`):
     Compares cluster sizes, median/mean physical metrics (PI MW, Duration, EnergyLoss MWh,
     Voltage kV), outage Type shares (Single / Common Cause / Cascade), and Main Cause purity
     across Unconstrained, Soft ML (lambda=1.0, 2.5), Cascade-Star Soft ML, Hybrid, and Hard ML.
  2. Multi-Row Event Grouping & Split Audit (`step3_event_split_analysis_<scope>.csv`):
     Quantifies how many multi-row events remain intact vs. split across clusters, broken down
     by homogeneous-cause events vs. mixed-cause events (`Same event & Different Cause`), plus
     a detailed breakdown of major multi-asset cascades (e.g., 2014-02#804, m=56).
  3. Cross-Cause Cannot-Link Feasibility & Quality Sweep (`step3_cross_cause_cl_feasibility_<scope>.csv`):
     Injects increasing fractions (0%, 1%, 5%, 10%, 25%, 100%) of cross-cause same-event pairs
     as Hard CL vs. Soft CL alongside same-event ML constraints, reporting feasibility rate,
     SSE, and constraint satisfaction.
  4. Row-Level Cluster Assignments (`step3_row_assignments_<scope>.csv`):
     Exports per-row cluster labels across all compared regimes for downstream plotting.

Usage in VS Code / PowerShell:
  python "my work/DATASET 2/national/step3_power_cluster_grouping.py"                # 2022 prototype
  python "my work/DATASET 2/national/step3_power_cluster_grouping.py" --scope full   # Full 2008-2022
"""

import argparse
from itertools import combinations
from pathlib import Path
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler

# Detect Gurobi 13.0 academic license; fall back to decomposed SciPy HiGHS MILP if unavailable
HAS_GUROBI = False
try:
    import gurobipy as gp
    from gurobipy import GRB

    _test_env = gp.Env(empty=True)
    _test_env.setParam("OutputFlag", 0)
    _test_env.start()
    _test_env.dispose()
    HAS_GUROBI = True
except Exception:
    HAS_GUROBI = False

BASE_DIR = Path(__file__).resolve().parent
FINAL_MAPPED_FILE = BASE_DIR / "final_event_id_mapped.csv"
RAW_MAPPED_FILE = BASE_DIR / "event_id_mapping.csv"


def signed_log1p(vals: np.ndarray) -> np.ndarray:
    return np.sign(vals) * np.log1p(np.abs(vals))


def normalize_outage_type(series: pd.Series) -> pd.Series:
    """Standardize whitespace/casing variants in Type ('Common', 'Common cause' -> 'Common Cause')."""
    s = series.astype(str).str.strip()
    lower = s.str.lower()
    out = pd.Series("Other", index=series.index)
    out[lower == "single"] = "Single"
    out[lower == "cascade"] = "Cascade"
    out[lower.str.startswith("common")] = "Common Cause"
    return out


def resolve_columns(df: pd.DataFrame) -> dict[str, str]:
    norm_map = {" ".join(str(c).split()): c for c in df.columns}
    required = {
        "eid": "Unique Event Identifier",
        "year": "Year",
        "ts": "Timestamp",
        "type": "Type",
        "role": "Isolated Event, Common Cause, Cascade suspect",
        "cause": "Main Cause",
        "region": "Region",
        "pi": "PI (MW) | Iterrupted Power (MW)",
        "dur": "DurationSec",
        "eng": "EnergyLoss(MWh)",
        "volt": "Source main voltage of power outage (kV)",
    }
    resolved = {}
    for key, norm_name in required.items():
        if norm_name not in norm_map:
            raise KeyError(f"Missing expected column '{norm_name}'. Available: {list(df.columns)}")
        resolved[key] = norm_map[norm_name]
    return resolved


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[ry] = rx


def identify_cascade_initiator(grp: pd.DataFrame, cols: dict[str, str]) -> int:
    roles = grp[cols["role"]].astype(str).str.strip()
    start_cand = grp[roles == "Starting Event or Isolated Event"]
    if len(start_cand) == 1:
        return int(start_cand.index[0])

    pool = start_cand if len(start_cand) > 1 else grp
    if pool["ts_parsed"].notna().any():
        min_ts = pool["ts_parsed"].min()
        ts_cand = pool[pool["ts_parsed"] == min_ts]
        if len(ts_cand) == 1:
            return int(ts_cand.index[0])
        pool = ts_cand

    pi_vals = pd.to_numeric(pool[cols["pi"]], errors="coerce").fillna(-np.inf)
    max_pi = pi_vals.max()
    pi_cand = pool[pi_vals == max_pi]
    return int(pi_cand.index.min())


def build_pair_tables(df: pd.DataFrame, cols: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy().reset_index(drop=True)
    df["ts_parsed"] = pd.to_datetime(df[cols["ts"]], dayfirst=True, errors="coerce")
    df["cause_clean"] = df[cols["cause"]].astype(str).str.strip()
    df["type_clean"] = normalize_outage_type(df[cols["type"]])

    clique_rows = []
    star_rows = []

    for eid, grp in df.groupby(cols["eid"], sort=False):
        m = len(grp)
        if m < 2:
            continue

        idxs = grp.index.tolist()
        causes = grp["cause_clean"].tolist()
        ts_vals = grp["ts_parsed"].tolist()
        types = grp["type_clean"].tolist()
        is_cascade_event = any(t == "Cascade" for t in types)
        root_idx = identify_cascade_initiator(grp, cols) if is_cascade_event else None

        for (a, i), (b, j) in combinations(enumerate(idxs), 2):
            dt = (
                abs((ts_vals[a] - ts_vals[b]).total_seconds())
                if pd.notna(ts_vals[a]) and pd.notna(ts_vals[b])
                else np.nan
            )
            same_cause = causes[a] == causes[b]
            is_hard_core = same_cause and (pd.notna(dt) and dt <= 3600.0)
            row_dict = {
                "i": i,
                "j": j,
                "event_id": eid,
                "m": m,
                "is_cascade": is_cascade_event,
                "same_cause": same_cause,
                "dt_sec": dt,
                "is_hard_core": is_hard_core,
                "w_clique": 1.0 / (m - 1),
            }
            clique_rows.append(row_dict)

            if is_cascade_event:
                if i == root_idx or j == root_idx:
                    star_rows.append(row_dict)
            else:
                star_rows.append(row_dict)

    return pd.DataFrame(clique_rows), pd.DataFrame(star_rows)


def solve_assignment_milp(
    cost_matrix: np.ndarray,
    agg_soft_ml: dict[tuple[int, int], float],
    agg_soft_cl: dict[tuple[int, int], float],
    penalty_P: float,
    hard_cl_comps: list[tuple[int, int]],
    K: int,
    time_limit_s: float = 30.0,
) -> tuple[str, np.ndarray | None]:
    """Exact MILP assignment step supporting Hard CL, Soft ML, and Soft CL via component decomposition."""
    new_labels = np.argmin(cost_matrix, axis=1)
    active_sml = [(ci, cj, w) for (ci, cj), w in agg_soft_ml.items() if penalty_P * w > 0.0]
    active_scl = [(ci, cj, w) for (ci, cj), w in agg_soft_cl.items() if penalty_P * w > 0.0]

    if not active_sml and not active_scl and not hard_cl_comps:
        return "OPTIMAL", new_labels

    involved = sorted(
        {c for ci, cj, _ in active_sml for c in (ci, cj)}
        | {c for ci, cj, _ in active_scl for c in (ci, cj)}
        | {c for ci, cj in hard_cl_comps for c in (ci, cj)}
    )
    pos_map = {c: idx for idx, c in enumerate(involved)}
    uf = UnionFind(len(involved))
    for ci, cj, _ in active_sml:
        uf.union(pos_map[ci], pos_map[cj])
    for ci, cj, _ in active_scl:
        uf.union(pos_map[ci], pos_map[cj])
    for ci, cj in hard_cl_comps:
        uf.union(pos_map[ci], pos_map[cj])

    subgraphs: dict[int, list[int]] = {}
    for idx, c in enumerate(involved):
        subgraphs.setdefault(uf.find(idx), []).append(c)

    # A subgraph is contested if any Hard CL exists, any Soft ML disagrees in argmin, or any Soft CL collides in argmin
    sml_edges_by_root: dict[int, list[tuple[int, int]]] = {}
    for ci, cj, _ in active_sml:
        sml_edges_by_root.setdefault(uf.find(pos_map[ci]), []).append((ci, cj))

    cl_edges_by_root: dict[int, list[tuple[int, int]]] = {}
    for ci, cj, _ in active_scl:
        cl_edges_by_root.setdefault(uf.find(pos_map[ci]), []).append((ci, cj))
    for ci, cj in hard_cl_comps:
        cl_edges_by_root.setdefault(uf.find(pos_map[ci]), []).append((ci, cj))

    contested_set = set()
    for r, nodes in subgraphs.items():
        has_hard_cl = any(uf.find(pos_map[ci]) == r for ci, _ in hard_cl_comps)
        sml_violated = any(new_labels[ci] != new_labels[cj] for ci, cj in sml_edges_by_root.get(r, []))
        cl_violated = any(new_labels[ci] == new_labels[cj] for ci, cj in cl_edges_by_root.get(r, []))
        if has_hard_cl or sml_violated or cl_violated:
            contested_set.update(nodes)

    if not contested_set:
        return "OPTIMAL", new_labels

    constrained_comps = sorted(contested_set)
    filt_sml = [(ci, cj, w) for ci, cj, w in active_sml if ci in contested_set and cj in contested_set]
    filt_scl = [(ci, cj, w) for ci, cj, w in active_scl if ci in contested_set and cj in contested_set]
    filt_hcl = [(ci, cj) for ci, cj in hard_cl_comps if ci in contested_set and cj in contested_set]

    if HAS_GUROBI:
        m = gp.Model("pccc_step3_assign")
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = time_limit_s
        z = m.addVars(constrained_comps, range(K), vtype=GRB.BINARY, name="z")
        for c in constrained_comps:
            m.addConstr(gp.quicksum(z[c, k] for k in range(K)) == 1)

        obj = gp.quicksum(
            float(cost_matrix[c, k]) * z[c, k] for c in constrained_comps for k in range(K)
        )
        for e_idx, (ci, cj, w_sum) in enumerate(filt_sml):
            y = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"yml_{e_idx}")
            for k in range(K):
                m.addConstr(y >= z[ci, k] - z[cj, k])
                m.addConstr(y >= z[cj, k] - z[ci, k])
            obj += float(penalty_P * w_sum) * y

        for e_idx, (ci, cj, w_sum) in enumerate(filt_scl):
            v = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"ycl_{e_idx}")
            for k in range(K):
                m.addConstr(v >= z[ci, k] + z[cj, k] - 1.0)
            obj += float(penalty_P * w_sum) * v

        for ci, cj in filt_hcl:
            for k in range(K):
                m.addConstr(z[ci, k] + z[cj, k] <= 1)

        m.setObjective(obj, GRB.MINIMIZE)
        m.optimize()
        if m.Status == GRB.INFEASIBLE or m.SolCount == 0:
            return "INFEASIBLE", None
        for c in constrained_comps:
            new_labels[c] = max(range(K), key=lambda k: z[c, k].X)
        return "OPTIMAL", new_labels

    # SciPy HiGHS MILP fallback
    C = len(constrained_comps)
    E_ml = len(filt_sml)
    E_cl = len(filt_scl)
    comp_to_pos = {c: idx for idx, c in enumerate(constrained_comps)}
    n_vars = C * K + E_ml + E_cl

    c_obj = np.zeros(n_vars, dtype=float)
    for idx, c in enumerate(constrained_comps):
        c_obj[idx * K : (idx + 1) * K] = cost_matrix[c, :]
    for e_idx, (_, _, w_sum) in enumerate(filt_sml):
        c_obj[C * K + e_idx] = float(penalty_P * w_sum)
    for e_idx, (_, _, w_sum) in enumerate(filt_scl):
        c_obj[C * K + E_ml + e_idx] = float(penalty_P * w_sum)

    integrality = np.zeros(n_vars, dtype=int)
    integrality[: C * K] = 1

    rows_i, cols_j, vals, lbs, ubs = [], [], [], [], []
    r = 0

    for idx in range(C):
        for k in range(K):
            rows_i.append(r)
            cols_j.append(idx * K + k)
            vals.append(1.0)
        lbs.append(1.0)
        ubs.append(1.0)
        r += 1

    for e_idx, (ci, cj, _) in enumerate(filt_sml):
        y_col = C * K + e_idx
        ci_idx, cj_idx = comp_to_pos[ci], comp_to_pos[cj]
        for k in range(K):
            rows_i.extend([r, r, r])
            cols_j.extend([ci_idx * K + k, cj_idx * K + k, y_col])
            vals.extend([1.0, -1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(0.0)
            r += 1

            rows_i.extend([r, r, r])
            cols_j.extend([cj_idx * K + k, ci_idx * K + k, y_col])
            vals.extend([1.0, -1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(0.0)
            r += 1

    for e_idx, (ci, cj, _) in enumerate(filt_scl):
        v_col = C * K + E_ml + e_idx
        ci_idx, cj_idx = comp_to_pos[ci], comp_to_pos[cj]
        for k in range(K):
            rows_i.extend([r, r, r])
            cols_j.extend([ci_idx * K + k, cj_idx * K + k, v_col])
            vals.extend([1.0, 1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(1.0)
            r += 1

    for ci, cj in filt_hcl:
        ci_idx, cj_idx = comp_to_pos[ci], comp_to_pos[cj]
        for k in range(K):
            rows_i.extend([r, r])
            cols_j.extend([ci_idx * K + k, cj_idx * K + k])
            vals.extend([1.0, 1.0])
            lbs.append(-np.inf)
            ubs.append(1.0)
            r += 1

    A = csc_matrix((vals, (rows_i, cols_j)), shape=(r, n_vars))
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(A, np.array(lbs), np.array(ubs)),
        options={"time_limit": time_limit_s},
    )
    if res.status == 2 or res.x is None:
        return "INFEASIBLE", None

    for idx, c in enumerate(constrained_comps):
        new_labels[c] = int(np.argmax(res.x[idx * K : (idx + 1) * K]))
    return "OPTIMAL", new_labels


def canonicalize_labels(node_labels: np.ndarray, eng_vals: np.ndarray, pi_vals: np.ndarray, K: int) -> np.ndarray:
    """Order cluster IDs 0..K-1 by ascending median EnergyLoss(MWh) (tie-break: median PI MW)."""
    stats = []
    for k in range(K):
        mask = node_labels == k
        if mask.any():
            stats.append((float(np.median(eng_vals[mask])), float(np.median(pi_vals[mask])), k))
        else:
            stats.append((np.inf, np.inf, k))
    stats.sort()
    remap = {old_k: new_k for new_k, (_, _, old_k) in enumerate(stats)}
    return np.array([remap[int(lbl)] for lbl in node_labels], dtype=int)


def run_pccc_with_labels(
    X: np.ndarray,
    K: int,
    clique_pairs_df: pd.DataFrame,
    hard_ml_pairs: list[tuple[int, int]],
    soft_ml_pairs: list[tuple[int, int]],
    soft_ml_weights: list[float],
    penalty_P: float,
    eng_vals: np.ndarray,
    pi_vals: np.ndarray,
    sse_base: float | None = None,
    hard_cl_pairs: list[tuple[int, int]] | None = None,
    soft_cl_pairs: list[tuple[int, int]] | None = None,
    soft_cl_weights: list[float] | None = None,
    seed: int = 42,
    max_iter: int = 15,
) -> tuple[dict, np.ndarray | None]:
    n, d = X.shape
    uf = UnionFind(n)
    for i, j in hard_ml_pairs:
        uf.union(i, j)
    roots = [uf.find(i) for i in range(n)]
    unique_roots = sorted(set(roots))
    root_to_comp = {r: idx for idx, r in enumerate(unique_roots)}
    comp_of_node = np.array([root_to_comp[r] for r in roots], dtype=int)
    n_comp = len(unique_roots)

    hard_cl_comps = []
    if hard_cl_pairs:
        for i, j in hard_cl_pairs:
            ci, cj = comp_of_node[i], comp_of_node[j]
            if ci == cj:
                return {
                    "status": "INFEASIBLE",
                    "sse": np.nan,
                    "delta_sse_pct": np.nan,
                    "clique_vio": np.nan,
                    "clique_sat_pct": np.nan,
                    "cl_vio": np.nan,
                    "cl_sat_pct": np.nan,
                    "sil": np.nan,
                    "dbi": np.nan,
                    "time_s": 0.0,
                }, None
            hard_cl_comps.append((min(ci, cj), max(ci, cj)))

    comp_size = np.bincount(comp_of_node, minlength=n_comp).astype(float)
    comp_sum_x = np.zeros((n_comp, d), dtype=float)
    np.add.at(comp_sum_x, comp_of_node, X)
    comp_mean_x = comp_sum_x / comp_size[:, None]

    agg_soft_ml: dict[tuple[int, int], float] = {}
    for (i, j), w in zip(soft_ml_pairs, soft_ml_weights):
        ci, cj = comp_of_node[i], comp_of_node[j]
        if ci != cj:
            key = (min(ci, cj), max(ci, cj))
            agg_soft_ml[key] = agg_soft_ml.get(key, 0.0) + w

    agg_soft_cl: dict[tuple[int, int], float] = {}
    if soft_cl_pairs and soft_cl_weights:
        for (i, j), w in zip(soft_cl_pairs, soft_cl_weights):
            ci, cj = comp_of_node[i], comp_of_node[j]
            key = (min(ci, cj), max(ci, cj))
            agg_soft_cl[key] = agg_soft_cl.get(key, 0.0) + w

    km = KMeans(n_clusters=K, n_init=5, random_state=seed)
    km.fit(comp_mean_x, sample_weight=comp_size)
    centroids = km.cluster_centers_.copy()
    labels_comp = km.labels_.copy()

    t0 = time.time()
    prev_labels = None
    for _ in range(max_iter):
        diff = comp_mean_x[:, None, :] - centroids[None, :, :]
        cost_matrix = comp_size[:, None] * np.sum(diff ** 2, axis=2)

        status, labels_comp = solve_assignment_milp(
            cost_matrix, agg_soft_ml, agg_soft_cl, penalty_P, hard_cl_comps, K
        )
        if status == "INFEASIBLE":
            return {
                "status": "INFEASIBLE",
                "sse": np.nan,
                "delta_sse_pct": np.nan,
                "clique_vio": np.nan,
                "clique_sat_pct": np.nan,
                "cl_vio": np.nan,
                "cl_sat_pct": np.nan,
                "sil": np.nan,
                "dbi": np.nan,
                "time_s": time.time() - t0,
            }, None

        for k in range(K):
            mask = labels_comp == k
            tot_sz = comp_size[mask].sum()
            if tot_sz > 0:
                centroids[k] = comp_sum_x[mask].sum(axis=0) / tot_sz

        if prev_labels is not None and np.array_equal(labels_comp, prev_labels):
            break
        prev_labels = labels_comp.copy()

    raw_node_labels = labels_comp[comp_of_node]
    sse = float(np.sum((X - centroids[raw_node_labels]) ** 2))
    delta_sse_pct = 0.0 if sse_base is None else 100.0 * (sse - sse_base) / sse_base

    node_labels = canonicalize_labels(raw_node_labels, eng_vals, pi_vals, K)

    clique_arr = clique_pairs_df[["i", "j"]].values
    clique_vio = int(np.sum(node_labels[clique_arr[:, 0]] != node_labels[clique_arr[:, 1]]))
    clique_sat_pct = 100.0 * (len(clique_arr) - clique_vio) / len(clique_arr)

    all_cl = (hard_cl_pairs or []) + (soft_cl_pairs or [])
    if all_cl:
        cl_arr = np.array(all_cl)
        cl_vio = int(np.sum(node_labels[cl_arr[:, 0]] == node_labels[cl_arr[:, 1]]))
        cl_sat_pct = 100.0 * (len(cl_arr) - cl_vio) / len(cl_arr)
    else:
        cl_vio, cl_sat_pct = 0, np.nan

    if len(np.unique(node_labels)) > 1:
        sil = float(silhouette_score(X, node_labels, sample_size=min(len(X), 10000), random_state=seed))
        dbi = float(davies_bouldin_score(X, node_labels))
    else:
        sil, dbi = np.nan, np.nan

    metrics = {
        "status": "OPTIMAL",
        "sse": sse,
        "delta_sse_pct": delta_sse_pct,
        "clique_vio": clique_vio,
        "clique_sat_pct": clique_sat_pct,
        "cl_vio": cl_vio,
        "cl_sat_pct": cl_sat_pct,
        "sil": sil,
        "dbi": dbi,
        "time_s": time.time() - t0,
    }
    return metrics, node_labels


def build_cluster_profiles(
    df_sub: pd.DataFrame, cols: dict[str, str], label_dict: dict[str, np.ndarray], K: int
) -> pd.DataFrame:
    """Compute operational & cause composition profiles for each cluster k=0..K-1 across regimes."""
    eid_col = cols["eid"]
    cause_series = df_sub[cols["cause"]].astype(str).str.strip()
    type_series = normalize_outage_type(df_sub[cols["type"]])
    pi_vals = pd.to_numeric(df_sub[cols["pi"]], errors="coerce").fillna(0.0).values
    dur_vals = pd.to_numeric(df_sub[cols["dur"]], errors="coerce").fillna(0.0).values
    eng_vals = pd.to_numeric(df_sub[cols["eng"]], errors="coerce").fillna(0.0).values
    volt_vals = pd.to_numeric(df_sub[cols["volt"]], errors="coerce").fillna(0.0).values

    profile_rows = []
    for regime_name, labels in label_dict.items():
        if labels is None:
            continue
        for k in range(K):
            mask = labels == k
            n_rows = int(mask.sum())
            if n_rows == 0:
                continue
            sub_types = type_series[mask]
            sub_causes = cause_series[mask]
            top_cause = sub_causes.value_counts().index[0]
            top_cause_pct = 100.0 * (sub_causes == top_cause).mean()

            profile_rows.append(
                {
                    "regime": regime_name,
                    "cluster_id": k,
                    "n_rows": n_rows,
                    "pct_rows": 100.0 * n_rows / len(df_sub),
                    "n_unique_events": int(df_sub.loc[mask, eid_col].nunique()),
                    "median_pi_mw": float(np.median(pi_vals[mask])),
                    "mean_pi_mw": float(np.mean(pi_vals[mask])),
                    "median_dur_sec": float(np.median(dur_vals[mask])),
                    "median_dur_hr": float(np.median(dur_vals[mask]) / 3600.0),
                    "median_energy_mwh": float(np.median(eng_vals[mask])),
                    "mean_energy_mwh": float(np.mean(eng_vals[mask])),
                    "median_voltage_kv": float(np.median(volt_vals[mask])),
                    "pct_single": 100.0 * (sub_types == "Single").mean(),
                    "pct_common_cause": 100.0 * (sub_types == "Common Cause").mean(),
                    "pct_cascade": 100.0 * (sub_types == "Cascade").mean(),
                    "top_cause": top_cause,
                    "top_cause_pct": float(top_cause_pct),
                    "pct_weather": 100.0 * (sub_causes == "Weather Related").mean(),
                    "pct_grid_instab": 100.0 * (sub_causes == "Grid instability").mean(),
                }
            )
    return pd.DataFrame(profile_rows)


def build_event_split_analysis(
    df_sub: pd.DataFrame, cols: dict[str, str], label_dict: dict[str, np.ndarray], K: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit which multi-row events stay intact vs. split across clusters (homogeneous vs. mixed-cause)."""
    eid_col = cols["eid"]
    cause_col = cols["cause"]
    type_col = cols["type"]

    df_work = pd.DataFrame(
        {
            "eid": df_sub[eid_col].values,
            "cause": df_sub[cause_col].astype(str).str.strip().values,
            "type": normalize_outage_type(df_sub[type_col]).values,
            "eng": pd.to_numeric(df_sub[cols["eng"]], errors="coerce").fillna(0.0).values,
        }
    )

    grp_meta = df_work.groupby("eid", sort=False).agg(
        m=("eid", "size"),
        n_causes=("cause", "nunique"),
        has_cascade=("type", lambda s: bool((s == "Cascade").any())),
        tot_eng_mwh=("eng", "sum"),
    )
    multi_meta = grp_meta[grp_meta["m"] >= 2].copy()
    multi_meta["is_mixed_cause"] = multi_meta["n_causes"] > 1

    summary_rows = []
    for regime_name, labels in label_dict.items():
        if labels is None:
            continue
        df_work["lbl"] = labels
        n_clust_per_ev = df_work.groupby("eid", sort=False)["lbl"].nunique()
        ev_df = multi_meta.join(n_clust_per_ev.rename("n_clusters"))
        ev_df["is_split"] = ev_df["n_clusters"] > 1

        for subset_label, sub in [
            ("All_MultiRow_Events", ev_df),
            ("Homogeneous_Cause_Events", ev_df[~ev_df["is_mixed_cause"]]),
            ("Mixed_Cause_Events", ev_df[ev_df["is_mixed_cause"]]),
            ("Cascade_Events", ev_df[ev_df["has_cascade"]]),
        ]:
            n_ev = len(sub)
            n_split = int(sub["is_split"].sum())
            summary_rows.append(
                {
                    "regime": regime_name,
                    "event_subset": subset_label,
                    "n_events": n_ev,
                    "n_intact_events": n_ev - n_split,
                    "n_split_events": n_split,
                    "pct_intact": 100.0 * (n_ev - n_split) / max(n_ev, 1),
                    "pct_split": 100.0 * n_split / max(n_ev, 1),
                }
            )

    # Top 10 largest events cluster distribution breakdown
    top_eids = multi_meta.sort_values(["m", "tot_eng_mwh"], ascending=False).head(10).index.tolist()
    top_rows = []
    for eid in top_eids:
        ev_rows = df_work[df_work["eid"] == eid]
        row_info = {
            "event_id": eid,
            "m_rows": int(len(ev_rows)),
            "n_distinct_causes": int(ev_rows["cause"].nunique()),
            "causes": "; ".join(sorted(ev_rows["cause"].unique())),
            "tot_energy_mwh": float(ev_rows["eng"].sum()),
        }
        for regime_name, labels in label_dict.items():
            if labels is None:
                continue
            ev_lbls = labels[df_work["eid"].values == eid]
            counts = [int((ev_lbls == k).sum()) for k in range(K)]
            row_info[f"{regime_name}_C0_C1_C2_C3"] = "/".join(map(str, counts))
        top_rows.append(row_info)

    return pd.DataFrame(summary_rows), pd.DataFrame(top_rows)


def main():
    parser = argparse.ArgumentParser(description="Step 3 Power-Outage Cluster Grouping & Feasibility Sweep")
    parser.add_argument("--scope", choices=["2022", "full"], default="2022", help="Run 2022 prototype or full 2008-2022 dataset")
    parser.add_argument("--k", type=int, default=4, help="Number of clusters K")
    args = parser.parse_args()

    solver_backend = "Gurobi 13.0" if HAS_GUROBI else "SciPy HiGHS MILP (Decomposed)"
    in_file = FINAL_MAPPED_FILE if FINAL_MAPPED_FILE.exists() else RAW_MAPPED_FILE
    df_map = pd.read_csv(in_file)
    cols = resolve_columns(df_map)

    if args.scope == "2022":
        df_sub = df_map[df_map[cols["year"]] == 2022].copy().reset_index(drop=True)
    else:
        df_sub = df_map.copy().reset_index(drop=True)

    # Extract Log1p_All4 + MinMax [0, 1] features
    log_col_names = ["pi_mw_log1p", "duration_sec_log1p", "energy_loss_mwh_log1p", "source_voltage_kv_log1p"]
    if all(c in df_sub.columns for c in log_col_names):
        X_raw_log = df_sub[log_col_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    else:
        raw_4 = df_sub[[cols["pi"], cols["dur"], cols["eng"], cols["volt"]]].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
        X_raw_log = signed_log1p(raw_4)

    X_sc = MinMaxScaler().fit_transform(X_raw_log)
    eng_vals = pd.to_numeric(df_sub[cols["eng"]], errors="coerce").fillna(0.0).values
    pi_vals = pd.to_numeric(df_sub[cols["pi"]], errors="coerce").fillna(0.0).values

    clique_df, star_df = build_pair_tables(df_sub, cols)
    all_clique_pairs = list(zip(clique_df["i"], clique_df["j"]))
    star_pairs = list(zip(star_df["i"], star_df["j"]))

    hard_core_clique = list(zip(clique_df.loc[clique_df["is_hard_core"], "i"], clique_df.loc[clique_df["is_hard_core"], "j"]))
    soft_rem_clique = list(zip(clique_df.loc[~clique_df["is_hard_core"], "i"], clique_df.loc[~clique_df["is_hard_core"], "j"]))
    soft_w_clique = clique_df.loc[~clique_df["is_hard_core"], "w_clique"].tolist()

    print(
        f"Input={in_file.name} | Solver={solver_backend} | Scope={args.scope} | Rows={len(df_sub):,} | "
        f"Events={df_sub[cols['eid']].nunique():,} | Clique pairs={len(clique_df):,}"
    )

    # 1. Run key regimes and capture canonicalized cluster assignments
    m_base, lbl_base = run_pccc_with_labels(
        X_sc, args.k, clique_df, [], [], [], 0.0, eng_vals, pi_vals
    )
    sse0 = m_base["sse"]
    P0 = sse0 / len(X_sc)

    m_soft1, lbl_soft1 = run_pccc_with_labels(
        X_sc, args.k, clique_df, [], all_clique_pairs, [1.0] * len(all_clique_pairs), 1.0 * P0, eng_vals, pi_vals, sse_base=sse0
    )
    m_soft25, lbl_soft25 = run_pccc_with_labels(
        X_sc, args.k, clique_df, [], all_clique_pairs, [1.0] * len(all_clique_pairs), 2.5 * P0, eng_vals, pi_vals, sse_base=sse0
    )
    m_star25, lbl_star25 = run_pccc_with_labels(
        X_sc, args.k, clique_df, [], star_pairs, [1.0] * len(star_pairs), 2.5 * P0, eng_vals, pi_vals, sse_base=sse0
    )
    m_hyb25, lbl_hyb25 = run_pccc_with_labels(
        X_sc, args.k, clique_df, hard_core_clique, soft_rem_clique, soft_w_clique, 2.5 * P0, eng_vals, pi_vals, sse_base=sse0
    )
    m_hard, lbl_hard = run_pccc_with_labels(
        X_sc, args.k, clique_df, all_clique_pairs, [], [], 0.0, eng_vals, pi_vals, sse_base=sse0
    )

    label_dict = {
        "0_Unconstrained": lbl_base,
        "2a_Soft_Clique_lam1.0": lbl_soft1,
        "2a_Soft_Clique_lam2.5": lbl_soft25,
        "2b_Soft_Star_lam2.5": lbl_star25,
        "3a_Hybrid_lam2.5": lbl_hyb25,
        "1a_Hard_ML_Clique": lbl_hard,
    }

    # Export Table 1: Cluster operational profiles
    profiles_df = build_cluster_profiles(df_sub, cols, label_dict, args.k)
    prof_path = BASE_DIR / f"step3_cluster_profiles_{args.scope}.csv"
    profiles_df.to_csv(prof_path, index=False)

    # Export Table 2: Multi-row event split audit + largest events inspection
    split_summary_df, top_events_df = build_event_split_analysis(df_sub, cols, label_dict, args.k)
    split_path = BASE_DIR / f"step3_event_split_analysis_{args.scope}.csv"
    top_ev_path = BASE_DIR / f"step3_top_events_grouping_{args.scope}.csv"
    split_summary_df.to_csv(split_path, index=False)
    top_events_df.to_csv(top_ev_path, index=False)

    # Export Table 3: Cross-cause Cannot-Link injection feasibility sweep (Hard vs. Soft)
    mixed_pairs_df = clique_df[~clique_df["same_cause"]].reset_index(drop=True)
    mixed_pairs_all = list(zip(mixed_pairs_df["i"], mixed_pairs_df["j"]))
    rng = np.random.default_rng(42)
    perm_idx = rng.permutation(len(mixed_pairs_all))

    cl_sweep_rows = []
    for frac in [0.0, 0.01, 0.05, 0.10, 0.25, 1.0]:
        n_cl = int(round(frac * len(mixed_pairs_all)))
        sampled_cl = [mixed_pairs_all[idx] for idx in perm_idx[:n_cl]]

        # Hard ML + Hard Cross-Cause CL
        res_h, _ = run_pccc_with_labels(
            X_sc, args.k, clique_df, all_clique_pairs, [], [], 0.0, eng_vals, pi_vals, sse_base=sse0, hard_cl_pairs=sampled_cl
        )
        cl_sweep_rows.append(
            {
                "cl_inject_pct": 100.0 * frac,
                "n_cross_cause_cl": n_cl,
                "setting": "Hard_ML_plus_Hard_CauseCL",
                **res_h,
            }
        )

        # Soft ML + Soft Cross-Cause CL (lambda = 2.5)
        res_s, _ = run_pccc_with_labels(
            X_sc,
            args.k,
            clique_df,
            [],
            all_clique_pairs,
            [1.0] * len(all_clique_pairs),
            2.5 * P0,
            eng_vals,
            pi_vals,
            sse_base=sse0,
            soft_cl_pairs=sampled_cl,
            soft_cl_weights=[1.0] * len(sampled_cl),
        )
        cl_sweep_rows.append(
            {
                "cl_inject_pct": 100.0 * frac,
                "n_cross_cause_cl": n_cl,
                "setting": "Soft_ML_plus_Soft_CauseCL_lam2.5",
                **res_s,
            }
        )

    cl_sweep_df = pd.DataFrame(cl_sweep_rows)
    cl_sweep_path = BASE_DIR / f"step3_cross_cause_cl_feasibility_{args.scope}.csv"
    cl_sweep_df.to_csv(cl_sweep_path, index=False)

    # Export Table 4: Row-level assignments
    assign_df = pd.DataFrame(
        {
            "processed_row_idx": np.arange(len(df_sub)),
            "Unique_Event_Identifier": df_sub[cols["eid"]].values,
            "Year": df_sub[cols["year"]].values,
            "Type_clean": normalize_outage_type(df_sub[cols["type"]]).values,
            "Main_Cause": df_sub[cols["cause"]].astype(str).str.strip().values,
            "PI_MW": pi_vals,
            "EnergyLoss_MWh": eng_vals,
            **{f"cluster_{k_name}": lbl for k_name, lbl in label_dict.items() if lbl is not None},
        }
    )
    assign_path = BASE_DIR / f"step3_row_assignments_{args.scope}.csv"
    assign_df.to_csv(assign_path, index=False)

    print("\n=== SAVED STEP 3 OUTPUT TABLES ===")
    for p in [prof_path, split_path, top_ev_path, cl_sweep_path, assign_path]:
        print(f"  - {p.name}")

    print("\n=== CLUSTER PROFILES SUMMARY ===")
    print(
        profiles_df[
            [
                "regime", "cluster_id", "n_rows", "pct_rows",
                "median_pi_mw", "median_dur_hr", "median_energy_mwh", "median_voltage_kv",
                "pct_single", "pct_common_cause", "pct_cascade", "top_cause", "top_cause_pct"
            ]
        ].to_string(index=False)
    )

    print("\n=== MULTI-ROW EVENT INTACT VS. SPLIT AUDIT ===")
    print(split_summary_df.to_string(index=False))

    print("\n=== CROSS-CAUSE CANNOT-LINK FEASIBILITY SWEEP ===")
    print(
        cl_sweep_df[
            ["cl_inject_pct", "n_cross_cause_cl", "setting", "status", "sse", "delta_sse_pct", "clique_sat_pct", "cl_sat_pct", "sil"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()