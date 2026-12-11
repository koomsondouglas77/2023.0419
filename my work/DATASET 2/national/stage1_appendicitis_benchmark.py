"""
stage1_appendicitis_benchmark.py
=============================================================================
Stage I Benchmark Verification & Noise Sensitivity Audit on UCI Appendicitis
(N = 106, d = 7, K = 2):
  1. Clean deterministic replication across p_c in {5%, 10%, 15%, 20%} and
     Seeds {24, 26, 30} -> stage1_clean_replication.csv (Table 4.1 & Fig 4.1)
  2. Stochastic confidence-weighted noise sweep across l in {0.5..1.0} and
     p_c in {5%, 10%, 15%, 20%} (144 runs) -> stage1_noisy_runs.csv and
     stage1_noisy_summary_table4_2.csv (reporting both Matched-Feasible n=6
     [p_c in {5%, 10%}] and All-Feasible n=12 ARI +/- SD for Table 4.2).
=============================================================================
"""

import math
from itertools import combinations
from pathlib import Path
import time
import urllib.request
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

HAS_GUROBI = False
try:
    import gurobipy as gp
    from gurobipy import GRB

    _env = gp.Env(empty=True)
    _env.setParam("OutputFlag", 0)
    _env.start()
    _env.dispose()
    HAS_GUROBI = True
except Exception:
    HAS_GUROBI = False

BASE_DIR = Path(__file__).resolve().parent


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


def load_appendicitis() -> tuple[np.ndarray, np.ndarray]:
    local_csv = BASE_DIR / "appendicitis.csv"
    if local_csv.exists():
        df = pd.read_csv(local_csv)
        X_raw = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        y = pd.factorize(pd.to_numeric(df.iloc[:, -1], errors="coerce"), sort=True)[0]
        X = StandardScaler().fit_transform(X_raw)
        return X, y

    urls = [
        "https://api.openml.org/data/v1/download/52950/appendicitis.arff",
        "https://www.openml.org/data/download/52950/appendicitis.arff",
    ]
    raw_text = None
    last_err = None
    for url in urls:
        try:
            raw_text = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", errors="replace")
            if "@data" in raw_text.lower():
                break
        except Exception as err:
            last_err = err

    if raw_text is None or "@data" not in raw_text.lower():
        raise RuntimeError(f"Failed to download UCI Appendicitis ARFF from OpenML: {last_err}")

    in_data = False
    rows = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if s.lower().startswith("@data"):
            in_data = True
            continue
        if not in_data or s.startswith("@"):
            continue
        tokens = [tok.strip().strip("'\"") for tok in (s.split(",") if "," in s else s.split())]
        if tokens:
            rows.append(tokens)

    arr = np.array(rows, dtype=object)
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T

    X_raw = arr[:, :-1].astype(float)
    y_raw = pd.to_numeric(pd.Series(arr[:, -1]), errors="coerce")
    y = pd.factorize(y_raw, sort=True)[0]

    # Cache clean CSV locally for instant offline reuse
    cols = [f"At{i + 1}" for i in range(X_raw.shape[1])] + ["Class"]
    cache_df = pd.DataFrame(X_raw, columns=cols[:-1])
    cache_df["Class"] = y
    cache_df.to_csv(local_csv, index=False)

    X = StandardScaler().fit_transform(X_raw)
    return X, y


def solve_mblp_step(
    cost_matrix: np.ndarray,
    agg_soft_ml: dict[tuple[int, int], float],
    agg_soft_cl: dict[tuple[int, int], float],
    penalty_P: float,
    hard_cl_comps: list[tuple[int, int]],
    K: int,
    time_limit_s: float = 15.0,
) -> tuple[str, np.ndarray | None]:
    n_comp = cost_matrix.shape[0]
    active_sml = [(ci, cj, w) for (ci, cj), w in agg_soft_ml.items() if penalty_P * w > 0.0]
    active_scl = [(ci, cj, w) for (ci, cj), w in agg_soft_cl.items() if penalty_P * w > 0.0]

    if not active_sml and not active_scl and not hard_cl_comps:
        return "OPTIMAL", np.argmin(cost_matrix, axis=1)

    if HAS_GUROBI:
        m = gp.Model("stage1_pccc")
        m.Params.OutputFlag = 0
        m.Params.TimeLimit = time_limit_s
        z = m.addVars(range(n_comp), range(K), vtype=GRB.BINARY, name="z")
        for c in range(n_comp):
            m.addConstr(gp.quicksum(z[c, k] for k in range(K)) == 1)

        obj = gp.quicksum(float(cost_matrix[c, k]) * z[c, k] for c in range(n_comp) for k in range(K))
        for e_idx, (ci, cj, w) in enumerate(active_sml):
            y = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"yml_{e_idx}")
            for k in range(K):
                m.addConstr(y >= z[ci, k] - z[cj, k])
                m.addConstr(y >= z[cj, k] - z[ci, k])
            obj += float(penalty_P * w) * y

        for e_idx, (ci, cj, w) in enumerate(active_scl):
            v = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"ycl_{e_idx}")
            for k in range(K):
                m.addConstr(v >= z[ci, k] + z[cj, k] - 1.0)
            obj += float(penalty_P * w) * v

        for ci, cj in hard_cl_comps:
            for k in range(K):
                m.addConstr(z[ci, k] + z[cj, k] <= 1)

        m.setObjective(obj, GRB.MINIMIZE)
        m.optimize()
        if m.Status == GRB.INFEASIBLE or m.SolCount == 0:
            return "INFEASIBLE", None
        labels = np.array([max(range(K), key=lambda k: z[c, k].X) for c in range(n_comp)], dtype=int)
        return "OPTIMAL", labels

    # SciPy HiGHS MILP fallback
    E_ml = len(active_sml)
    E_cl = len(active_scl)
    n_vars = n_comp * K + E_ml + E_cl
    c_obj = np.zeros(n_vars, dtype=float)
    for c in range(n_comp):
        c_obj[c * K : (c + 1) * K] = cost_matrix[c, :]
    for e_idx, (_, _, w) in enumerate(active_sml):
        c_obj[n_comp * K + e_idx] = float(penalty_P * w)
    for e_idx, (_, _, w) in enumerate(active_scl):
        c_obj[n_comp * K + E_ml + e_idx] = float(penalty_P * w)

    integrality = np.zeros(n_vars, dtype=int)
    integrality[: n_comp * K] = 1

    rows_i, cols_j, vals, lbs, ubs = [], [], [], [], []
    r = 0
    for c in range(n_comp):
        for k in range(K):
            rows_i.append(r)
            cols_j.append(c * K + k)
            vals.append(1.0)
        lbs.append(1.0)
        ubs.append(1.0)
        r += 1

    for e_idx, (ci, cj, _) in enumerate(active_sml):
        y_col = n_comp * K + e_idx
        for k in range(K):
            rows_i.extend([r, r, r])
            cols_j.extend([ci * K + k, cj * K + k, y_col])
            vals.extend([1.0, -1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(0.0)
            r += 1

            rows_i.extend([r, r, r])
            cols_j.extend([cj * K + k, ci * K + k, y_col])
            vals.extend([1.0, -1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(0.0)
            r += 1

    for e_idx, (ci, cj, _) in enumerate(active_scl):
        v_col = n_comp * K + E_ml + e_idx
        for k in range(K):
            rows_i.extend([r, r, r])
            cols_j.extend([ci * K + k, cj * K + k, v_col])
            vals.extend([1.0, 1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(1.0)
            r += 1

    for ci, cj in hard_cl_comps:
        for k in range(K):
            rows_i.extend([r, r])
            cols_j.extend([ci * K + k, cj * K + k])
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
    labels = np.array([int(np.argmax(res.x[c * K : (c + 1) * K])) for c in range(n_comp)], dtype=int)
    return "OPTIMAL", labels


def fit_pccc_stage1(
    X: np.ndarray,
    y_true: np.ndarray,
    K: int = 2,
    hard_ml: list[tuple[int, int]] | None = None,
    hard_cl: list[tuple[int, int]] | None = None,
    soft_ml: list[tuple[int, int, float]] | None = None,
    soft_cl: list[tuple[int, int, float]] | None = None,
    penalty_P: float = 0.0,
    seed: int = 24,
    max_iter: int = 15,
) -> tuple[dict, list[float]]:
    n, d = X.shape
    hard_ml = hard_ml or []
    hard_cl = hard_cl or []
    soft_ml = soft_ml or []
    soft_cl = soft_cl or []

    uf = UnionFind(n)
    for i, j in hard_ml:
        uf.union(i, j)
    roots = [uf.find(i) for i in range(n)]
    unique_roots = sorted(set(roots))
    root_to_comp = {r: idx for idx, r in enumerate(unique_roots)}
    comp_of_node = np.array([root_to_comp[r] for r in roots], dtype=int)
    n_comp = len(unique_roots)

    hard_cl_comps = []
    for i, j in hard_cl:
        ci, cj = comp_of_node[i], comp_of_node[j]
        if ci == cj:
            return {
                "status": "INFEASIBLE",
                "inertia": np.nan,
                "delta_int": np.nan,
                "ari": np.nan,
                "sil": np.nan,
                "violated_pairs": np.nan,
                "time_s": 0.0,
            }, []
        hard_cl_comps.append((min(ci, cj), max(ci, cj)))

    comp_size = np.bincount(comp_of_node, minlength=n_comp).astype(float)
    comp_sum_x = np.zeros((n_comp, d), dtype=float)
    np.add.at(comp_sum_x, comp_of_node, X)
    comp_mean_x = comp_sum_x / comp_size[:, None]

    # Huygens intra-supernode contraction constant
    delta_int = float(np.sum((X - comp_mean_x[comp_of_node]) ** 2))

    agg_sml: dict[tuple[int, int], float] = {}
    for i, j, w in soft_ml:
        ci, cj = comp_of_node[i], comp_of_node[j]
        if ci != cj:
            key = (min(ci, cj), max(ci, cj))
            agg_sml[key] = agg_sml.get(key, 0.0) + w

    agg_scl: dict[tuple[int, int], float] = {}
    for i, j, w in soft_cl:
        ci, cj = comp_of_node[i], comp_of_node[j]
        key = (min(ci, cj), max(ci, cj))
        agg_scl[key] = agg_scl.get(key, 0.0) + w

    km = KMeans(n_clusters=K, n_init=5, random_state=seed)
    km.fit(comp_mean_x, sample_weight=comp_size)
    centroids = km.cluster_centers_.copy()
    labels_comp = km.labels_.copy()

    t0 = time.time()
    prev_labels = None
    ofv_dist_trace = []

    for _ in range(max_iter):
        diff = comp_mean_x[:, None, :] - centroids[None, :, :]
        cost_matrix = comp_size[:, None] * np.sum(diff ** 2, axis=2)

        status, labels_comp = solve_mblp_step(
            cost_matrix, agg_sml, agg_scl, penalty_P, hard_cl_comps, K
        )
        if status == "INFEASIBLE":
            return {
                "status": "INFEASIBLE",
                "inertia": np.nan,
                "delta_int": delta_int,
                "ari": np.nan,
                "sil": np.nan,
                "violated_pairs": np.nan,
                "time_s": time.time() - t0,
            }, []

        ofv_dist = float(sum(cost_matrix[c, labels_comp[c]] for c in range(n_comp)))
        ofv_dist_trace.append(ofv_dist)

        for k in range(K):
            mask = labels_comp == k
            tot_sz = comp_size[mask].sum()
            if tot_sz > 0:
                centroids[k] = comp_sum_x[mask].sum(axis=0) / tot_sz

        if prev_labels is not None and np.array_equal(labels_comp, prev_labels):
            break
        prev_labels = labels_comp.copy()

    node_labels = labels_comp[comp_of_node]
    inertia = float(np.sum((X - centroids[node_labels]) ** 2))
    ari = float(adjusted_rand_score(y_true, node_labels))
    sil = (
        float(silhouette_score(X, node_labels))
        if len(np.unique(node_labels)) > 1
        else np.nan
    )

    vio = 0
    for i, j in hard_ml:
        vio += int(node_labels[i] != node_labels[j])
    for i, j in hard_cl:
        vio += int(node_labels[i] == node_labels[j])
    for i, j, _ in soft_ml:
        vio += int(node_labels[i] != node_labels[j])
    for i, j, _ in soft_cl:
        vio += int(node_labels[i] == node_labels[j])

    return {
        "status": "OPTIMAL",
        "inertia": inertia,
        "delta_int": delta_int,
        "ari": ari,
        "sil": sil,
        "violated_pairs": vio,
        "time_s": time.time() - t0,
    }, ofv_dist_trace


def sample_pair_constraints(
    y: np.ndarray, p_c: float, l_bound: float, rng_seed: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    n = len(y)
    m = math.ceil(p_c * n)
    rng = np.random.default_rng(rng_seed)
    idx = np.sort(rng.choice(n, size=m, replace=False))

    hard_ml, hard_cl, soft_ml, soft_cl = [], [], [], []
    for i, j in combinations(idx.tolist(), 2):
        o_ij = 1.0 if l_bound >= 1.0 else float(rng.uniform(l_bound, 1.0))
        r_ij = float(rng.uniform(0.0, 1.0))
        w_ij = 2.0 * (o_ij - 0.5)
        is_same = (y[i] == y[j]) if (r_ij <= o_ij) else (y[i] != y[j])

        if is_same:
            hard_ml.append((i, j))
            soft_ml.append((i, j, w_ij))
        else:
            hard_cl.append((i, j))
            soft_cl.append((i, j, w_ij))
    return hard_ml, hard_cl, soft_ml, soft_cl


def main() -> None:
    X, y = load_appendicitis()
    seeds = [24, 26, 30]
    p_c_grid = [0.05, 0.10, 0.15, 0.20]

    # 1. Unconstrained baseline & Clean Hard PCCC Replication (Table 4.1)
    clean_rows = []
    trace_rows = []
    base_inertias = {}
    for s in seeds:
        res_u, _ = fit_pccc_stage1(X, y, K=2, seed=s)
        base_inertias[s] = res_u["inertia"]
        clean_rows.append({"p_c": 0.0, "seed": s, **res_u})

    for pc in p_c_grid:
        h_ml, h_cl, _, _ = sample_pair_constraints(y, pc, l_bound=1.0, rng_seed=42)
        for s in seeds:
            res, trace = fit_pccc_stage1(X, y, K=2, hard_ml=h_ml, hard_cl=h_cl, seed=s)
            clean_rows.append({"p_c": pc, "seed": s, **res})
            for it, ofv in enumerate(trace, start=1):
                trace_rows.append({"p_c": pc, "seed": s, "iter": it, "ofv_dist": ofv})

    clean_df = pd.DataFrame(clean_rows)
    clean_df.to_csv(BASE_DIR / "stage1_clean_replication.csv", index=False)
    pd.DataFrame(trace_rows).to_csv(BASE_DIR / "stage1_convergence_traces.csv", index=False)

    # 2. Noisy Supervision Sweep: Hard vs Soft PCCC (Table 4.2 & Figs 4.2-4.3)
    noisy_rows = []
    for l_val in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
        for pc in p_c_grid:
            h_ml, h_cl, s_ml, s_cl = sample_pair_constraints(
                y, pc, l_bound=l_val, rng_seed=int(round(1000 * l_val + 100 * pc))
            )
            for s in seeds:
                P0 = base_inertias[s] / len(X)
                res_h, _ = fit_pccc_stage1(X, y, K=2, hard_ml=h_ml, hard_cl=h_cl, seed=s)
                noisy_rows.append({"l_bound": l_val, "p_c": pc, "seed": s, "formulation": "Hard PCCC", **res_h})

                res_s, _ = fit_pccc_stage1(X, y, K=2, soft_ml=s_ml, soft_cl=s_cl, penalty_P=P0, seed=s)
                noisy_rows.append({"l_bound": l_val, "p_c": pc, "seed": s, "formulation": "Soft PCCC", **res_s})

    noisy_df = pd.DataFrame(noisy_rows)
    noisy_df.to_csv(BASE_DIR / "stage1_noisy_runs.csv", index=False)

    # Build Table 4.2 summary with both Matched-Feasible (n=6, p_c<=10%) and All-Feasible (n=12) ARI
    summary_4_2 = []
    for l_val in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
        sub_l = noisy_df[np.isclose(noisy_df["l_bound"], l_val)]
        hard_opt = sub_l[(sub_l["formulation"] == "Hard PCCC") & (sub_l["status"] == "OPTIMAL")]
        hard_feas_keys = set(zip(hard_opt["p_c"], hard_opt["seed"]))

        for form in ["Hard PCCC", "Soft PCCC"]:
            sub_f = sub_l[sub_l["formulation"] == form]
            feas_sub = sub_f[sub_f["status"] == "OPTIMAL"]
            matched_mask = pd.Series(
                [(p, s) in hard_feas_keys for p, s in zip(feas_sub["p_c"], feas_sub["seed"])],
                index=feas_sub.index,
                dtype=bool,
            )
            matched_sub = feas_sub[matched_mask]

            summary_4_2.append({
                "l_bound": l_val,
                "formulation": form,
                "feas_pct": 100.0 * len(feas_sub) / len(sub_f),
                "n_feas": len(feas_sub),
                "matched_n": len(matched_sub),
                "matched_ari_mean": float(matched_sub["ari"].mean()),
                "matched_ari_sd": float(matched_sub["ari"].std(ddof=1)),
                "all_feas_ari_mean": float(feas_sub["ari"].mean()),
                "all_feas_ari_sd": float(feas_sub["ari"].std(ddof=1)),
                "mean_inertia": float(feas_sub["inertia"].mean()),
                "mean_sil": float(feas_sub["sil"].mean()),
                "mean_viol_pairs": float(feas_sub["violated_pairs"].mean()),
                "mean_time_s": float(feas_sub["time_s"].mean()),
            })

    sum_4_2_df = pd.DataFrame(summary_4_2)
    sum_4_2_df.to_csv(BASE_DIR / "stage1_noisy_summary_table4_2.csv", index=False)
    print("=== TABLE 4.2 SUMMARY (MATCHED-FEASIBLE vs ALL-FEASIBLE ARI) ===")
    print(sum_4_2_df.to_string(index=False))


if __name__ == "__main__":
    main()