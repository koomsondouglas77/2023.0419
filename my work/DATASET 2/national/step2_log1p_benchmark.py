"""
Step 2: Log-Transformed (signed log1p) Benchmark for PCCC
=========================================================
Evaluates Pairwise Constrained Clustering (PCCC) on signed_log1p features from
`final_event_id_mapped.csv`, directly comparable to `step2_linear_baseline.py`.

Compares two log1p feature representations across MinMax [0, 1] and Z-Score scalers:
  - Log1p_All4: log1p on PI (MW), DurationSec, EnergyLoss (MWh), and Source Voltage (kV)
  - Log1p_3Impact_LinVolt: log1p on PI (MW), DurationSec, EnergyLoss (MWh) + linear Voltage (kV)

And evaluates all constraint regimes (Complete Clique vs. Cascade Initiator-Star):
  0.  Unconstrained K-Means baseline (SSE_0, P_0 = SSE_0 / n)
  1a. Pure Hard Must-Links - Complete Clique: m*(m-1)/2 pairs per event
  1b. Pure Hard Must-Links - Cascade Initiator-Star: (m-1) root->victim pairs for Cascades
  1c. Pure Hard Must-Links + Hard Cause Cannot-Links (infeasibility check)
  2a. Uniform Soft Must-Links - Complete Clique topology
  2b. Uniform Soft Must-Links - Cascade Initiator-Star topology
  3a. Hybrid (Hard Core ML on same-cause dt<=1h + 1/(m-1) Soft ML on remaining Clique pairs)
  3b. Hybrid (Hard Core ML on same-cause dt<=1h + 1/(m-1) Soft ML on remaining Cascade-Star pairs)

Usage in VS Code / PowerShell:
  python step2_log1p_benchmark.py                 # Fast prototype on Year = 2022
  python step2_log1p_benchmark.py --scope full    # Full 2008-2022 dataset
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
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Verify Gurobi license compatibility before enabling; otherwise fall back to SciPy HiGHS MILP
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
    """Apply sign(x) * log(1 + |x|) cleanly across zeros and negative values."""
    return np.sign(vals) * np.log1p(np.abs(vals))


def resolve_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map normalized whitespace-collapsed names to exact DataFrame column headers."""
    norm_map = {" ".join(str(c).split()): c for c in df.columns}
    required = {
        "eid": "Unique Event Identifier",
        "year": "Year",
        "ts": "Timestamp",
        "type": "Type",
        "role": "Isolated Event, Common Cause, Cascade suspect",
        "cause": "Main Cause",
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
    """
    Identify the primary initiating asset row index for a multi-row event using:
      Tier 1: Explicit 'Starting Event or Isolated Event' label
      Tier 2: Earliest parsed Timestamp among candidate rows
      Tier 3: Highest interrupted power PI (MW), breaking remaining ties by earliest row order
    """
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
    """
    Build pairwise constraint tables on 0..len(df)-1:
      1. clique_pairs_df: All unordered pairs {i, j} within each Unique Event Identifier
      2. star_cascade_pairs_df: (m-1) initiator->victim pairs for Cascade events,
         and standard clique pairs for Common Cause / Single multi-row events.
    """
    df = df.copy().reset_index(drop=True)
    df["ts_parsed"] = pd.to_datetime(df[cols["ts"]], dayfirst=True, errors="coerce")
    df["cause_clean"] = df[cols["cause"]].astype(str).str.strip()
    df["type_clean"] = df[cols["type"]].astype(str).str.strip()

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


def solve_assignment_milp(cost_matrix, agg_soft, penalty_P, hard_cl_comps, K, time_limit_s=30.0):
    """Exact assignment step with connected-component decomposition."""
    new_labels = np.argmin(cost_matrix, axis=1)
    active_soft = [
        (ci, cj, w_sum)
        for (ci, cj), w_sum in agg_soft.items()
        if penalty_P * w_sum > 0.0
    ]
    if not active_soft and not hard_cl_comps:
        return "OPTIMAL", new_labels

    involved = sorted(
        {c for ci, cj, _ in active_soft for c in (ci, cj)}
        | {c for ci, cj in hard_cl_comps for c in (ci, cj)}
    )
    pos_map = {c: idx for idx, c in enumerate(involved)}
    uf = UnionFind(len(involved))
    for ci, cj, _ in active_soft:
        uf.union(pos_map[ci], pos_map[cj])
    for ci, cj in hard_cl_comps:
        uf.union(pos_map[ci], pos_map[cj])

    cl_involved = {c for ci, cj in hard_cl_comps for c in (ci, cj)}
    subgraphs: dict[int, list[int]] = {}
    for idx, c in enumerate(involved):
        r = uf.find(idx)
        subgraphs.setdefault(r, []).append(c)

    contested_set = set()
    for nodes in subgraphs.values():
        has_cl = any(c in cl_involved for c in nodes)
        if has_cl:
            contested_set.update(nodes)
        else:
            first_lbl = new_labels[nodes[0]]
            if any(new_labels[c] != first_lbl for c in nodes[1:]):
                contested_set.update(nodes)

    if not contested_set:
        return "OPTIMAL", new_labels

    constrained_comps = sorted(contested_set)
    filt_soft = [(ci, cj, w_sum) for ci, cj, w_sum in active_soft if ci in contested_set and cj in contested_set]
    filt_cl = [(ci, cj) for ci, cj in hard_cl_comps if ci in contested_set and cj in contested_set]

    if HAS_GUROBI:
        m = gp.Model("pccc_log1p_assign")
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = time_limit_s
        z = m.addVars(constrained_comps, range(K), vtype=GRB.BINARY, name="z")
        for c in constrained_comps:
            m.addConstr(gp.quicksum(z[c, k] for k in range(K)) == 1)

        obj = gp.quicksum(
            float(cost_matrix[c, k]) * z[c, k] for c in constrained_comps for k in range(K)
        )
        for e_idx, (ci, cj, w_sum) in enumerate(filt_soft):
            y = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"y_{e_idx}")
            for k in range(K):
                m.addConstr(y >= z[ci, k] - z[cj, k])
                m.addConstr(y >= z[cj, k] - z[ci, k])
            obj += float(penalty_P * w_sum) * y

        for ci, cj in filt_cl:
            for k in range(K):
                m.addConstr(z[ci, k] + z[cj, k] <= 1)

        m.setObjective(obj, GRB.MINIMIZE)
        m.optimize()
        if m.Status == GRB.INFEASIBLE or m.SolCount == 0:
            return "INFEASIBLE", None
        for c in constrained_comps:
            new_labels[c] = max(range(K), key=lambda k: z[c, k].X)
        return "OPTIMAL", new_labels

    C = len(constrained_comps)
    E = len(filt_soft)
    comp_to_pos = {c: idx for idx, c in enumerate(constrained_comps)}
    n_vars = C * K + E

    c_obj = np.zeros(n_vars, dtype=float)
    for idx, c in enumerate(constrained_comps):
        c_obj[idx * K : (idx + 1) * K] = cost_matrix[c, :]
    for e_idx, (_, _, w_sum) in enumerate(filt_soft):
        c_obj[C * K + e_idx] = float(penalty_P * w_sum)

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

    for e_idx, (ci, cj, _) in enumerate(filt_soft):
        y_col = C * K + e_idx
        ci_idx = comp_to_pos[ci]
        cj_idx = comp_to_pos[cj]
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

    for ci, cj in filt_cl:
        ci_idx = comp_to_pos[ci]
        cj_idx = comp_to_pos[cj]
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


def run_pccc(
    X: np.ndarray,
    K: int,
    clique_pairs_df: pd.DataFrame,
    star_pairs_df: pd.DataFrame,
    hard_ml_pairs: list[tuple[int, int]],
    soft_ml_pairs: list[tuple[int, int]],
    soft_weights: list[float],
    penalty_P: float,
    sse_base: float | None = None,
    hard_cl_pairs: list[tuple[int, int]] | None = None,
    seed: int = 42,
    max_iter: int = 15,
) -> dict:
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
                    "pen_cost": np.nan,
                    "total_obj": np.nan,
                    "clique_vio": np.nan,
                    "clique_sat_pct": np.nan,
                    "star_vio": np.nan,
                    "star_sat_pct": np.nan,
                    "sil": np.nan,
                    "dbi": np.nan,
                    "time_s": 0.0,
                }
            hard_cl_comps.append((min(ci, cj), max(ci, cj)))

    comp_size = np.bincount(comp_of_node, minlength=n_comp).astype(float)
    comp_sum_x = np.zeros((n_comp, d), dtype=float)
    np.add.at(comp_sum_x, comp_of_node, X)
    comp_mean_x = comp_sum_x / comp_size[:, None]

    agg_soft = {}
    for (i, j), w in zip(soft_ml_pairs, soft_weights):
        ci, cj = comp_of_node[i], comp_of_node[j]
        if ci != cj:
            key = (min(ci, cj), max(ci, cj))
            agg_soft[key] = agg_soft.get(key, 0.0) + w

    km = KMeans(n_clusters=K, n_init=5, random_state=seed)
    km.fit(comp_mean_x, sample_weight=comp_size)
    centroids = km.cluster_centers_.copy()
    labels_comp = km.labels_.copy()

    t0 = time.time()
    prev_labels = None
    for _ in range(max_iter):
        diff = comp_mean_x[:, None, :] - centroids[None, :, :]
        cost_matrix = comp_size[:, None] * np.sum(diff ** 2, axis=2)

        status, labels_comp = solve_assignment_milp(cost_matrix, agg_soft, penalty_P, hard_cl_comps, K)
        if status == "INFEASIBLE":
            return {
                "status": "INFEASIBLE",
                "sse": np.nan,
                "delta_sse_pct": np.nan,
                "pen_cost": np.nan,
                "total_obj": np.nan,
                "clique_vio": np.nan,
                "clique_sat_pct": np.nan,
                "star_vio": np.nan,
                "star_sat_pct": np.nan,
                "sil": np.nan,
                "dbi": np.nan,
                "time_s": time.time() - t0,
            }

        for k in range(K):
            mask = labels_comp == k
            tot_sz = comp_size[mask].sum()
            if tot_sz > 0:
                centroids[k] = comp_sum_x[mask].sum(axis=0) / tot_sz

        if prev_labels is not None and np.array_equal(labels_comp, prev_labels):
            break
        prev_labels = labels_comp.copy()

    node_labels = labels_comp[comp_of_node]
    sse = float(np.sum((X - centroids[node_labels]) ** 2))
    delta_sse_pct = 0.0 if sse_base is None else 100.0 * (sse - sse_base) / sse_base

    clique_arr = clique_pairs_df[["i", "j"]].values
    clique_vio = int(np.sum(node_labels[clique_arr[:, 0]] != node_labels[clique_arr[:, 1]]))
    clique_sat_pct = 100.0 * (len(clique_arr) - clique_vio) / len(clique_arr)

    star_arr = star_pairs_df[["i", "j"]].values
    star_vio = int(np.sum(node_labels[star_arr[:, 0]] != node_labels[star_arr[:, 1]]))
    star_sat_pct = 100.0 * (len(star_arr) - star_vio) / len(star_arr)

    if soft_ml_pairs:
        s_arr = np.array(soft_ml_pairs)
        s_w = np.array(soft_weights)
        s_vio = (node_labels[s_arr[:, 0]] != node_labels[s_arr[:, 1]]).astype(float)
        pen_cost = float(penalty_P * np.sum(s_w * s_vio))
    else:
        pen_cost = 0.0

    if len(np.unique(node_labels)) > 1:
        sil = float(silhouette_score(X, node_labels, sample_size=min(len(X), 10000), random_state=seed))
        dbi = float(davies_bouldin_score(X, node_labels))
    else:
        sil, dbi = np.nan, np.nan

    return {
        "status": "OPTIMAL",
        "sse": sse,
        "delta_sse_pct": delta_sse_pct,
        "pen_cost": pen_cost,
        "total_obj": sse + pen_cost,
        "clique_vio": clique_vio,
        "clique_sat_pct": clique_sat_pct,
        "star_vio": star_vio,
        "star_sat_pct": star_sat_pct,
        "sil": sil,
        "dbi": dbi,
        "time_s": time.time() - t0,
    }


def extract_log_features(df_sub: pd.DataFrame, cols: dict[str, str]) -> dict[str, np.ndarray]:
    """Load precomputed log1p columns from final_event_id_mapped.csv or compute on the fly."""
    log_col_names = ["pi_mw_log1p", "duration_sec_log1p", "energy_loss_mwh_log1p", "source_voltage_kv_log1p"]
    if all(c in df_sub.columns for c in log_col_names):
        X_all4 = df_sub[log_col_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    else:
        raw_4 = df_sub[[cols["pi"], cols["dur"], cols["eng"], cols["volt"]]].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
        X_all4 = signed_log1p(raw_4)

    volt_lin = pd.to_numeric(df_sub[cols["volt"]], errors="coerce").fillna(0.0).values[:, None]
    X_3impact_linvolt = np.hstack([X_all4[:, :3], volt_lin])

    return {
        "Log1p_All4": X_all4,
        "Log1p_3Impact_LinVolt": X_3impact_linvolt,
    }


def main():
    parser = argparse.ArgumentParser(description="Step 2 Log-Transformed (log1p) PCCC Benchmark")
    parser.add_argument("--scope", choices=["2022", "full"], default="2022", help="Run Year 2022 prototype or full 2008-2022 dataset")
    parser.add_argument("--k", type=int, default=4, help="Number of clusters K")
    parser.add_argument(
        "--feature-set",
        choices=["both", "all4", "3impact_linvolt"],
        default="both",
        help="Evaluate all-4 log1p features, 3-log1p + linear voltage, or both",
    )
    args = parser.parse_args()

    solver_backend = "Gurobi 13.0" if HAS_GUROBI else "SciPy HiGHS MILP (Decomposed)"
    in_file = FINAL_MAPPED_FILE if FINAL_MAPPED_FILE.exists() else RAW_MAPPED_FILE
    df_map = pd.read_csv(in_file)
    cols = resolve_columns(df_map)

    if args.scope == "2022":
        df_sub = df_map[df_map[cols["year"]] == 2022].copy().reset_index(drop=True)
        out_csv = BASE_DIR / "step2_log1p_benchmark_2022.csv"
        lin_csv = BASE_DIR / "step2_linear_baseline_2022.csv"
    else:
        df_sub = df_map.copy().reset_index(drop=True)
        out_csv = BASE_DIR / "step2_log1p_benchmark_full.csv"
        lin_csv = BASE_DIR / "step2_linear_baseline_full.csv"

    clique_df, star_df = build_pair_tables(df_sub, cols)
    print(
        f"Input={in_file.name} | Solver={solver_backend} | Scope={args.scope} | Rows={len(df_sub):,} | "
        f"Clique pairs={len(clique_df):,} | Cascade-Star pairs={len(star_df):,}"
    )

    feat_sets_all = extract_log_features(df_sub, cols)
    if args.feature_set == "all4":
        feat_sets = {"Log1p_All4": feat_sets_all["Log1p_All4"]}
    elif args.feature_set == "3impact_linvolt":
        feat_sets = {"Log1p_3Impact_LinVolt": feat_sets_all["Log1p_3Impact_LinVolt"]}
    else:
        feat_sets = feat_sets_all

    # Compact log1p penalty grid covering Baumann & Hochbaum's lambda ~ 1 region up to saturation
    lam_grid = [0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0]

    all_clique_pairs = list(zip(clique_df["i"], clique_df["j"]))
    star_pairs = list(zip(star_df["i"], star_df["j"]))

    hard_core_clique = list(zip(clique_df.loc[clique_df["is_hard_core"], "i"], clique_df.loc[clique_df["is_hard_core"], "j"]))
    soft_rem_clique = list(zip(clique_df.loc[~clique_df["is_hard_core"], "i"], clique_df.loc[~clique_df["is_hard_core"], "j"]))
    soft_w_clique = clique_df.loc[~clique_df["is_hard_core"], "w_clique"].tolist()

    hard_core_star = list(zip(star_df.loc[star_df["is_hard_core"], "i"], star_df.loc[star_df["is_hard_core"], "j"]))
    soft_rem_star = list(zip(star_df.loc[~star_df["is_hard_core"], "i"], star_df.loc[~star_df["is_hard_core"], "j"]))
    soft_w_star = star_df.loc[~star_df["is_hard_core"], "w_clique"].tolist()

    mixed_row = clique_df[~clique_df["same_cause"]].iloc[0]
    hard_cl_conflict = [(int(mixed_row["i"]), int(mixed_row["j"]))]

    rows = []
    for fset_name, X_base in feat_sets.items():
        scalers = {
            "MinMax": MinMaxScaler().fit_transform(X_base),
            "ZScore": StandardScaler().fit_transform(X_base),
        }
        for sc_name, X_sc in scalers.items():
            base = run_pccc(X_sc, args.k, clique_df, star_df, [], [], [], 0.0)
            sse0 = base["sse"]
            P0 = sse0 / len(X_sc)
            rows.append({
                "feature_set": fset_name, "scaler": sc_name, "regime": "0_Unconstrained_KMeans",
                "n_constraints": 0, "lambda": 0.0, "P_val": 0.0, **base
            })

            hard_clique = run_pccc(X_sc, args.k, clique_df, star_df, all_clique_pairs, [], [], 0.0, sse_base=sse0)
            rows.append({
                "feature_set": fset_name, "scaler": sc_name, "regime": "1a_Hard_ML_Clique",
                "n_constraints": len(all_clique_pairs), "lambda": np.inf, "P_val": np.inf, **hard_clique
            })

            hard_star = run_pccc(X_sc, args.k, clique_df, star_df, star_pairs, [], [], 0.0, sse_base=sse0)
            rows.append({
                "feature_set": fset_name, "scaler": sc_name, "regime": "1b_Hard_ML_CascadeStar",
                "n_constraints": len(star_pairs), "lambda": np.inf, "P_val": np.inf, **hard_star
            })

            hard_cl = run_pccc(X_sc, args.k, clique_df, star_df, all_clique_pairs, [], [], 0.0, sse_base=sse0, hard_cl_pairs=hard_cl_conflict)
            rows.append({
                "feature_set": fset_name, "scaler": sc_name, "regime": "1c_Hard_ML_plus_CauseCL",
                "n_constraints": len(all_clique_pairs) + 1, "lambda": np.inf, "P_val": np.inf, **hard_cl
            })

            for lam in lam_grid:
                sml_clique = run_pccc(X_sc, args.k, clique_df, star_df, [], all_clique_pairs, [1.0] * len(all_clique_pairs), lam * P0, sse_base=sse0)
                rows.append({
                    "feature_set": fset_name, "scaler": sc_name, "regime": "2a_Soft_ML_Clique",
                    "n_constraints": len(all_clique_pairs), "lambda": lam, "P_val": lam * P0, **sml_clique
                })

                sml_star = run_pccc(X_sc, args.k, clique_df, star_df, [], star_pairs, [1.0] * len(star_pairs), lam * P0, sse_base=sse0)
                rows.append({
                    "feature_set": fset_name, "scaler": sc_name, "regime": "2b_Soft_ML_CascadeStar",
                    "n_constraints": len(star_pairs), "lambda": lam, "P_val": lam * P0, **sml_star
                })

                hyb_clique = run_pccc(X_sc, args.k, clique_df, star_df, hard_core_clique, soft_rem_clique, soft_w_clique, lam * P0, sse_base=sse0)
                rows.append({
                    "feature_set": fset_name, "scaler": sc_name, "regime": "3a_Hybrid_HardCore_SoftClique",
                    "n_constraints": len(hard_core_clique) + len(soft_rem_clique), "lambda": lam, "P_val": lam * P0, **hyb_clique
                })

                hyb_star = run_pccc(X_sc, args.k, clique_df, star_df, hard_core_star, soft_rem_star, soft_w_star, lam * P0, sse_base=sse0)
                rows.append({
                    "feature_set": fset_name, "scaler": sc_name, "regime": "3b_Hybrid_HardCore_SoftStar",
                    "n_constraints": len(hard_core_star) + len(soft_rem_star), "lambda": lam, "P_val": lam * P0, **hyb_star
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved log1p benchmark results to: {out_csv}")

    show_cols = [
        "feature_set", "scaler", "regime", "n_constraints", "lambda",
        "status", "sse", "delta_sse_pct", "clique_vio", "clique_sat_pct", "star_sat_pct", "sil", "dbi", "time_s"
    ]
    print(out_df[show_cols].to_string(index=False))

    if lin_csv.exists():
        lin_df = pd.read_csv(lin_csv)
        print(f"\n=== QUICK COMPARISON: LINEAR ({lin_csv.name}) VS. LOG1P ({out_csv.name}) ===")
        lin_base = lin_df[lin_df["regime"].isin(["0_Unconstrained_KMeans", "1a_Hard_ML_Only"])][
            ["scaler", "regime", "sse", "clique_sat_pct", "sil", "dbi"]
        ]
        print("Linear Baseline:")
        print(lin_base.to_string(index=False))
        log_base = out_df[out_df["regime"].isin(["0_Unconstrained_KMeans", "1a_Hard_ML_Clique", "1b_Hard_ML_CascadeStar"])][
            ["feature_set", "scaler", "regime", "sse", "delta_sse_pct", "clique_sat_pct", "sil", "dbi"]
        ]
        print("\nLog1p Benchmark:")
        print(log_base.to_string(index=False))


if __name__ == "__main__":
    main()