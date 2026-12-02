"""
Step 2: Linear Baseline Benchmark for PCCC (No Log Transform)
=============================================================
Evaluates Pairwise Constrained Clustering (PCCC) on linear MinMax [0, 1] and Z-Score
features from `event_id_mapping.csv`, comparing:
  0. Unconstrained K-Means baseline (SSE_0, P_0 = SSE_0 / n)
  1a. Pure Hard Must-Links (all same-event pairs)
  1b. Pure Hard Must-Links + Hard Cause Cannot-Links (infeasibility demonstration)
  2a. Uniform Soft Must-Links - Complete Clique topology: m*(m-1)/2 pairs per event
  2b. Soft Must-Links - Cascade Initiator-Star topology: (m-1) root->victim pairs for Cascades
  3.  Hybrid (Hard Core ML on same-cause dt<=1h + Clique-Weighted Soft ML on mixed/delayed)

Usage in VS Code / PowerShell:
  python step2_linear_baseline.py                 # Fast prototype on Year = 2022
  python step2_linear_baseline.py --scope full    # Full 2008-2022 dataset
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
MAPPING_FILE = BASE_DIR / "event_id_mapping.csv"


def resolve_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map normalized whitespace-collapsed names to exact DataFrame column headers (handles \\r\\n vs \\n)."""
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
            raise KeyError(f"Missing expected column '{norm_name}'. Available columns: {list(df.columns)}")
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
      Tier 1: Explicit 'Starting Event or Isolated Event' label in
              'Isolated Event, Common Cause, Cascade suspect'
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
    Build two pairwise tables on index 0..len(df)-1:
      1. clique_pairs_df: All unordered pairs {i, j} within each Unique Event Identifier (m*(m-1)/2)
      2. star_cascade_pairs_df: Uses (m-1) initiator->victim pairs for Cascade events,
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
    active_soft = [
        (ci, cj, w_sum)
        for (ci, cj), w_sum in agg_soft.items()
        if penalty_P * w_sum > 0.0
    ]
    constrained_comps = sorted(
        {c for ci, cj, _ in active_soft for c in (ci, cj)}
        | {c for ci, cj in hard_cl_comps for c in (ci, cj)}
    )
    new_labels = np.argmin(cost_matrix, axis=1)
    if not constrained_comps:
        return "OPTIMAL", new_labels

    if HAS_GUROBI:
        m = gp.Model("pccc_linear_assign")
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = time_limit_s
        z = m.addVars(constrained_comps, range(K), vtype=GRB.BINARY, name="z")
        for c in constrained_comps:
            m.addConstr(gp.quicksum(z[c, k] for k in range(K)) == 1)

        obj = gp.quicksum(
            float(cost_matrix[c, k]) * z[c, k] for c in constrained_comps for k in range(K)
        )
        for e_idx, (ci, cj, w_sum) in enumerate(active_soft):
            y = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"y_{e_idx}")
            for k in range(K):
                m.addConstr(y >= z[ci, k] - z[cj, k])
                m.addConstr(y >= z[cj, k] - z[ci, k])
            obj += float(penalty_P * w_sum) * y

        for ci, cj in hard_cl_comps:
            for k in range(K):
                m.addConstr(z[ci, k] + z[cj, k] <= 1)

        m.setObjective(obj, GRB.MINIMIZE)
        m.optimize()
        if m.Status == GRB.INFEASIBLE or m.SolCount == 0:
            return "INFEASIBLE", None
        for c in constrained_comps:
            new_labels[c] = max(range(K), key=lambda k: z[c, k].X)
        return "OPTIMAL", new_labels

    # SciPy HiGHS MILP solver
    C = len(constrained_comps)
    E = len(active_soft)
    comp_to_pos = {c: idx for idx, c in enumerate(constrained_comps)}
    n_vars = C * K + E

    c_obj = np.zeros(n_vars, dtype=float)
    for idx, c in enumerate(constrained_comps):
        c_obj[idx * K : (idx + 1) * K] = cost_matrix[c, :]
    for e_idx, (_, _, w_sum) in enumerate(active_soft):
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

    for e_idx, (ci, cj, _) in enumerate(active_soft):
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

    for ci, cj in hard_cl_comps:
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
    eval_pairs_df: pd.DataFrame,
    hard_ml_pairs: list[tuple[int, int]],
    soft_ml_pairs: list[tuple[int, int]],
    soft_weights: list[float],
    penalty_P: float,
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
                    "pen_cost": np.nan,
                    "total_obj": np.nan,
                    "clique_vio": np.nan,
                    "clique_sat_pct": np.nan,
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
                "pen_cost": np.nan,
                "total_obj": np.nan,
                "clique_vio": np.nan,
                "clique_sat_pct": np.nan,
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

    eval_arr = eval_pairs_df[["i", "j"]].values
    violated = int(np.sum(node_labels[eval_arr[:, 0]] != node_labels[eval_arr[:, 1]]))
    sat_pct = 100.0 * (len(eval_arr) - violated) / len(eval_arr)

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
        "pen_cost": pen_cost,
        "total_obj": sse + pen_cost,
        "clique_vio": violated,
        "clique_sat_pct": sat_pct,
        "sil": sil,
        "dbi": dbi,
        "time_s": time.time() - t0,
    }


def main():
    parser = argparse.ArgumentParser(description="Step 2 Linear Baseline PCCC Benchmark")
    parser.add_argument("--scope", choices=["2022", "full"], default="2022", help="Run Year 2022 prototype or full 2008-2022 dataset")
    parser.add_argument("--k", type=int, default=4, help="Number of clusters K")
    args = parser.parse_args()

    solver_backend = "Gurobi" if HAS_GUROBI else "SciPy HiGHS MILP"
    df_map = pd.read_csv(MAPPING_FILE)
    cols = resolve_columns(df_map)

    if args.scope == "2022":
        df_sub = df_map[df_map[cols["year"]] == 2022].copy().reset_index(drop=True)
        out_csv = BASE_DIR / "step2_linear_baseline_2022.csv"
    else:
        df_sub = df_map.copy().reset_index(drop=True)
        out_csv = BASE_DIR / "step2_linear_baseline_full.csv"

    clique_df, star_df = build_pair_tables(df_sub, cols)
    print(
        f"Solver={solver_backend} | Scope={args.scope} | Rows={len(df_sub):,} | "
        f"Clique pairs={len(clique_df):,} | Cascade-Star pairs={len(star_df):,}"
    )

    feat_cols = [cols["pi"], cols["dur"], cols["eng"], cols["volt"]]
    X_raw = df_sub[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    scalers = {
        "MinMax": (MinMaxScaler().fit_transform(X_raw), [5.0, 10.0, 25.0, 100.0]),
        "ZScore": (StandardScaler().fit_transform(X_raw), [10.0, 50.0, 100.0, 250.0]),
    }

    all_clique_pairs = list(zip(clique_df["i"], clique_df["j"]))
    star_pairs = list(zip(star_df["i"], star_df["j"]))
    hard_core_pairs = list(zip(clique_df.loc[clique_df["is_hard_core"], "i"], clique_df.loc[clique_df["is_hard_core"], "j"]))
    soft_rem_pairs = list(zip(clique_df.loc[~clique_df["is_hard_core"], "i"], clique_df.loc[~clique_df["is_hard_core"], "j"]))
    soft_rem_w_clique = clique_df.loc[~clique_df["is_hard_core"], "w_clique"].tolist()

    mixed_row = clique_df[~clique_df["same_cause"]].iloc[0]
    hard_cl_conflict = [(int(mixed_row["i"]), int(mixed_row["j"]))]

    rows = []
    for sc_name, (X_sc, lam_grid) in scalers.items():
        base = run_pccc(X_sc, args.k, clique_df, [], [], [], 0.0)
        P0 = base["sse"] / len(X_sc)
        rows.append({"scaler": sc_name, "regime": "0_Unconstrained_KMeans", "n_constraints": 0, "lambda": 0.0, "P_val": 0.0, **base})

        hard_only = run_pccc(X_sc, args.k, clique_df, all_clique_pairs, [], [], 0.0)
        rows.append({"scaler": sc_name, "regime": "1a_Hard_ML_Only", "n_constraints": len(all_clique_pairs), "lambda": np.inf, "P_val": np.inf, **hard_only})

        hard_cl = run_pccc(X_sc, args.k, clique_df, all_clique_pairs, [], [], 0.0, hard_cl_pairs=hard_cl_conflict)
        rows.append({"scaler": sc_name, "regime": "1b_Hard_ML_plus_CauseCL", "n_constraints": len(all_clique_pairs) + 1, "lambda": np.inf, "P_val": np.inf, **hard_cl})

        for lam in lam_grid:
            sml_clique = run_pccc(X_sc, args.k, clique_df, [], all_clique_pairs, [1.0] * len(all_clique_pairs), lam * P0)
            rows.append({"scaler": sc_name, "regime": "2a_Soft_ML_Clique", "n_constraints": len(all_clique_pairs), "lambda": lam, "P_val": lam * P0, **sml_clique})

            sml_star = run_pccc(X_sc, args.k, clique_df, [], star_pairs, [1.0] * len(star_pairs), lam * P0)
            rows.append({"scaler": sc_name, "regime": "2b_Soft_ML_CascadeStar", "n_constraints": len(star_pairs), "lambda": lam, "P_val": lam * P0, **sml_star})

            hyb = run_pccc(X_sc, args.k, clique_df, hard_core_pairs, soft_rem_pairs, soft_rem_w_clique, lam * P0)
            rows.append({"scaler": sc_name, "regime": "3_Hybrid_HardCore_SoftMixed", "n_constraints": len(hard_core_pairs) + len(soft_rem_pairs), "lambda": lam, "P_val": lam * P0, **hyb})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved linear baseline results to: {out_csv}")
    print(out_df[["scaler", "regime", "n_constraints", "lambda", "status", "sse", "clique_vio", "clique_sat_pct", "sil", "dbi"]].to_string(index=False))


if __name__ == "__main__":
    main()