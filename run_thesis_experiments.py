"""
run_thesis_experiments.py
=============================================================================
Master Reproducible Experiment Runner for Thesis:
  "Evaluating PCCC Under Pairwise Constraint Noise"

Generates all tables and raw logs required for the 4 December draft:
  1. Table 6 Replication (All 12 Appendicitis runs: Seeds 24, 26, 30 across
     5%, 10%, 15%, 20% with metric='squared_euclidean' set explicitly).
  2. Seed 24 Worked Example (Comparing default metric mismatch vs. explicit
     metric='squared_euclidean', documenting the contraction constant 76.5519).
  3. Main Thesis Noise Experiment on Appendicitis (comparing No Constraints,
     Hard Constraints with injected errors, and Confidence-Weighted Soft
     Constraints with the exact same pairs and injected errors across all
     24 noisy constraint files and Seeds 24, 26, 30).
=============================================================================
"""

import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from src.pccc import pccc


def compute_inertia(X: np.ndarray, labels: np.ndarray) -> float:
    """Computes exact Within-Cluster Sum of Squares (Inertia) in original space."""
    wcss = 0.0
    for c in np.unique(labels):
        pts = X[labels == c]
        if len(pts) > 0:
            centroid = pts.mean(axis=0)
            wcss += np.sum((pts - centroid) ** 2)
    return float(wcss)


def count_violations(pairs, labels, expected_same=True) -> int:
    """Counts violated pairwise constraints on final labels."""
    if not pairs:
        return 0
    return sum(
        1 for u, v in pairs
        if (expected_same and labels[int(u)] != labels[int(v)])
        or (not expected_same and labels[int(u)] == labels[int(v)])
    )


def main():
    print("=" * 95)
    print("MASTER THESIS EXPERIMENT SUITE: EVALUATING PCCC UNDER PAIRWISE CONSTRAINT NOISE")
    print("=" * 95)

    # Paths
    data_file = Path("data/processed data/COL1/appendicitis_data.csv")
    clean_cs_dir = Path("data/processed data/COL1/constraint sets")
    noisy_cs_dir = Path("data/processed data/COL1/noisy constraint sets")

    out_dir = Path("results") / "thesis_experiments"
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if not data_file.exists():
        raise FileNotFoundError(f"Missing dataset: {data_file.resolve()}")

    df = pd.read_csv(data_file)
    X = df.iloc[:, :-1].values.astype(float)
    y = df.iloc[:, -1].values
    k = len(np.unique(y))
    seeds = [24, 26, 30]
    percentages = ["0.05", "0.1", "0.15", "0.2"]

    paper_table6 = {
        "0.05": {"opt_inertia": 491.80, "paper_pccc_inertia": 491.80, "paper_time": 0.3},
        "0.1":  {"opt_inertia": 544.18, "paper_pccc_inertia": 544.18, "paper_time": 0.3},
        "0.15": {"opt_inertia": 612.93, "paper_pccc_inertia": 612.93, "paper_time": 0.1},
        "0.2":  {"opt_inertia": 612.93, "paper_pccc_inertia": 612.93, "paper_time": 0.1},
    }

    # ==========================================================================
    # PART 1: TABLE 6 REPLICATION (ALL 12 RUNS WITH metric='squared_euclidean')
    # ==========================================================================
    print("\n" + "-" * 95)
    print("PART 1: TABLE 6 HARD-CONSTRAINT REPLICATION (metric='squared_euclidean')")
    print("-" * 95)

    runs_12 = []
    for pc in percentages:
        cs_file = clean_cs_dir / f"appendicitis_constraints_{pc}.json"
        with open(cs_file, "r") as f:
            cs = json.load(f)
        ml, cl = cs.get("ml", []), cs.get("cl", [])

        for seed in seeds:
            t0 = time.perf_counter()
            out = pccc(
                X,
                k,
                ml=ml,
                cl=cl,
                metric="squared_euclidean",
                cluster_repositioning="none",
                dynamic_n_neighbors="none",
                random_state=seed,
                log_flag=True,
            )
            rt = float(out.get("log", {}).get("total_runtime", time.perf_counter() - t0))
            labels = out["labels"]
            inertia = compute_inertia(X, labels)
            ari = float(adjusted_rand_score(y, labels))
            sil = float(silhouette_score(X, labels))
            vio_ml = count_violations(ml, labels, expected_same=True)
            vio_cl = count_violations(cl, labels, expected_same=False)

            iters_df = pd.DataFrame(out["log"]["iterations"])
            iters_df.columns = [c.strip() for c in iters_df.columns]
            iters_df.insert(0, "iteration", np.arange(1, len(iters_df) + 1))
            iters_df["full_inertia"] = inertia
            iters_df["contraction_constant"] = inertia - iters_df["ofv_distance"]
            iters_df.to_csv(logs_dir / f"table6_sqeuc_cs{pc}_seed{seed}.csv", index=False)

            final_ofv_dist = float(iters_df["ofv_distance"].iloc[-1])
            contraction_const = inertia - final_ofv_dist

            runs_12.append({
                "Constraint_Pct": f"{int(round(float(pc)*100))}%",
                "pc": pc,
                "Seed": seed,
                "Iterations_Logged": len(iters_df),
                "Final_OFV_Distance": round(final_ofv_dist, 4),
                "Contraction_Constant": round(contraction_const, 4),
                "Full_Space_Inertia": round(inertia, 4),
                "Hard_Violations": vio_ml + vio_cl,
                "ARI": round(ari, 4),
                "Silhouette": round(sil, 4),
                "Runtime_s": round(rt, 4),
            })

            print(
                f"[+] CS {int(round(float(pc)*100)):2d}% | Seed {seed} | "
                f"Inertia: {inertia:8.4f} | OFV_dist: {final_ofv_dist:8.4f} | "
                f"Contraction Const: {contraction_const:7.4f} | Vio: {vio_ml + vio_cl} | ARI: {ari:.4f}"
            )

    df_12 = pd.DataFrame(runs_12)
    df_12.to_csv(out_dir / "table6_all_12_runs.csv", index=False)

    # Regenerate Table 6 summary from the 12 runs
    t6_summary = []
    for pc in percentages:
        sub = df_12[df_12["pc"] == pc]
        ref = paper_table6[pc]
        min_in = float(sub["Full_Space_Inertia"].min())
        mean_in = float(sub["Full_Space_Inertia"].mean())
        opt_gap = ((min_in - ref["opt_inertia"]) / ref["opt_inertia"]) * 100.0
        t6_summary.append({
            "Dataset": "Appendicitis",
            "Constraint_Set": f"{int(round(float(pc)*100))}%",
            "Optimal_Inertia": ref["opt_inertia"],
            "Paper_PCCC_Min_Inertia": ref["paper_pccc_inertia"],
            "Our_PCCC_Min_Inertia": round(min_in, 4),
            "Our_PCCC_Mean_Inertia": round(mean_in, 4),
            "Opt_Gap_Pct": round(opt_gap, 4),
            "Our_Total_Runtime_s": round(float(sub["Runtime_s"].sum()), 4),
            "Paper_PCCC_Runtime_s": ref["paper_time"],
            "Mean_ARI": round(float(sub["ARI"].mean()), 4),
        })
    df_t6_summary = pd.DataFrame(t6_summary)
    df_t6_summary.to_csv(out_dir / "table6_summary_sqeuclidean.csv", index=False)
    print("\n[+] Table 6 Summary (Squared Euclidean):")
    print(df_t6_summary.to_string(index=False))

    # ==========================================================================
    # PART 2: SEED 24 WORKED EXAMPLE (DEFAULT METRIC MISMATCH VS. EXPLICIT)
    # ==========================================================================
    print("\n" + "-" * 95)
    print("PART 2: SEED 24 WORKED EXAMPLE (UPSTREAM DISTANCE METRIC DISCREPANCY)")
    print("-" * 95)

    with open(clean_cs_dir / "appendicitis_constraints_0.05.json", "r") as f:
        cs_05 = json.load(f)

    worked_rows = []
    for mode_label, metric_arg in [
        ("Default (Assign: sqeuclidean | Stop: euclidean)", None),
        ("Explicit (Assign: sqeuclidean | Stop: sqeuclidean)", "squared_euclidean"),
    ]:
        kw = {"metric": metric_arg} if metric_arg else {}
        out_w = pccc(
            X,
            k,
            ml=cs_05["ml"],
            cl=cs_05["cl"],
            cluster_repositioning="none",
            dynamic_n_neighbors="none",
            random_state=24,
            log_flag=True,
            **kw,
        )
        in_w = compute_inertia(X, out_w["labels"])
        it_w = pd.DataFrame(out_w["log"]["iterations"])
        it_w.columns = [c.strip() for c in it_w.columns]
        for idx, r in it_w.iterrows():
            worked_rows.append({
                "Configuration": mode_label,
                "Logged_Iteration": idx + 1,
                "Supernode_OFV_Distance": round(float(r["ofv_distance"]), 4),
                "Returned_Full_Space_Inertia": round(in_w, 4),
                "Implied_Contraction_Diff": round(in_w - float(r["ofv_distance"]), 4),
                "Returned_ARI": round(float(adjusted_rand_score(y, out_w["labels"])), 4),
            })

    df_worked = pd.DataFrame(worked_rows)
    df_worked.to_csv(out_dir / "seed24_worked_example.csv", index=False)
    print(df_worked.to_string(index=False))

    # ==========================================================================
    # PART 3: MAIN THESIS EXPERIMENT — PAIRWISE CONSTRAINT NOISE COMPARISON
    # ==========================================================================
    print("\n" + "-" * 95)
    print("PART 3: MAIN EXPERIMENT — NO CONSTRAINTS VS. HARD VS. SOFT UNDER NOISE")
    print("-" * 95)

    # 3A. Baseline: No Constraints across Seeds 24, 26, 30
    no_const_records = []
    for seed in seeds:
        t0 = time.perf_counter()
        out_nc = pccc(
            X,
            k,
            ml=[],
            cl=[],
            metric="squared_euclidean",
            cluster_repositioning="none",
            dynamic_n_neighbors="none",
            random_state=seed,
            log_flag=True,
        )
        rt_nc = float(out_nc.get("log", {}).get("total_runtime", time.perf_counter() - t0))
        lbl_nc = out_nc["labels"]
        no_const_records.append({
            "Setting": "No Constraints",
            "Noise_Lower_Bound_l": "N/A",
            "Constraint_Pct": "0%",
            "Seed": seed,
            "Feasible": 1,
            "Inertia": compute_inertia(X, lbl_nc),
            "ARI": float(adjusted_rand_score(y, lbl_nc)),
            "Silhouette": float(silhouette_score(X, lbl_nc)),
            "Violated_Pairs": 0,
            "Total_Pairs": 0,
            "Runtime_s": rt_nc,
        })
    df_no_const = pd.DataFrame(no_const_records)

    # 3B. Noisy Constraint Sets: Hard vs. Soft on Identical Pairs & Injected Errors
    noise_levels = ["0.50", "0.60", "0.70", "0.80", "0.90", "1.00"]
    noise_runs = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        for nl in noise_levels:
            for pc in percentages:
                noisy_file = noisy_cs_dir / f"appendicitis_noisy_constraints_{nl}_{pc}.json"
                if not noisy_file.exists():
                    raise FileNotFoundError(f"Missing noisy file: {noisy_file.resolve()}")

                with open(noisy_file, "r") as f:
                    ncs = json.load(f)

                # Extract the exact generated noisy pairs (stored in sml/scl with weights)
                noisy_ml_pairs = ncs.get("sml", [])
                noisy_cl_pairs = ncs.get("scl", [])
                sml_weights = ncs.get("sml_proba", None)
                scl_weights = ncs.get("scl_proba", None)
                total_pairs = len(noisy_ml_pairs) + len(noisy_cl_pairs)

                # Count how many of those pairs are actually false (injected errors vs ground truth y)
                true_errors = sum(1 for u, v in noisy_ml_pairs if y[int(u)] != y[int(v)]) + \
                              sum(1 for u, v in noisy_cl_pairs if y[int(u)] == y[int(v)])

                for seed in seeds:
                    # --- Setting 1: Hard Constraints (Strict enforcement of noisy pairs) ---
                    t0 = time.perf_counter()
                    out_hard = pccc(
                        X,
                        k,
                        ml=noisy_ml_pairs,
                        cl=noisy_cl_pairs,
                        metric="squared_euclidean",
                        cluster_repositioning="none",
                        dynamic_n_neighbors="none",
                        random_state=seed,
                        log_flag=True,
                    )
                    rt_hard = time.perf_counter() - t0

                    if out_hard and "labels" in out_hard and out_hard["labels"] is not None:
                        lbl_h = out_hard["labels"]
                        vio_h = count_violations(noisy_ml_pairs, lbl_h, True) + \
                                count_violations(noisy_cl_pairs, lbl_h, False)
                        noise_runs.append({
                            "Setting": "Hard Constraints (Noisy)",
                            "Noise_Lower_Bound_l": float(nl),
                            "Constraint_Pct": f"{int(round(float(pc)*100))}%",
                            "pc": pc,
                            "Seed": seed,
                            "Total_Pairs": total_pairs,
                            "Injected_False_Pairs": true_errors,
                            "Feasible": 1,
                            "Inertia": compute_inertia(X, lbl_h),
                            "ARI": float(adjusted_rand_score(y, lbl_h)),
                            "Silhouette": float(silhouette_score(X, lbl_h)),
                            "Violated_Pairs": vio_h,
                            "Runtime_s": float(out_hard.get("log", {}).get("total_runtime", rt_hard)),
                        })
                    else:
                        noise_runs.append({
                            "Setting": "Hard Constraints (Noisy)",
                            "Noise_Lower_Bound_l": float(nl),
                            "Constraint_Pct": f"{int(round(float(pc)*100))}%",
                            "pc": pc,
                            "Seed": seed,
                            "Total_Pairs": total_pairs,
                            "Injected_False_Pairs": true_errors,
                            "Feasible": 0,
                            "Inertia": np.nan,
                            "ARI": np.nan,
                            "Silhouette": np.nan,
                            "Violated_Pairs": np.nan,
                            "Runtime_s": rt_hard,
                        })

                    # --- Setting 2: Soft Constraints (Confidence-weighted same pairs) ---
                    t0 = time.perf_counter()
                    out_soft = pccc(
                        X,
                        k,
                        ml=[],
                        cl=[],
                        sml=noisy_ml_pairs,
                        scl=noisy_cl_pairs,
                        sml_weights=sml_weights,
                        scl_weights=scl_weights,
                        metric="squared_euclidean",
                        cluster_repositioning="none",
                        dynamic_n_neighbors="none",
                        random_state=seed,
                        log_flag=True,
                    )
                    rt_soft = time.perf_counter() - t0

                    if out_soft and "labels" in out_soft and out_soft["labels"] is not None:
                        lbl_s = out_soft["labels"]
                        vio_s = count_violations(noisy_ml_pairs, lbl_s, True) + \
                                count_violations(noisy_cl_pairs, lbl_s, False)
                        noise_runs.append({
                            "Setting": "Soft Constraints (Confidence-Weighted)",
                            "Noise_Lower_Bound_l": float(nl),
                            "Constraint_Pct": f"{int(round(float(pc)*100))}%",
                            "pc": pc,
                            "Seed": seed,
                            "Total_Pairs": total_pairs,
                            "Injected_False_Pairs": true_errors,
                            "Feasible": 1,
                            "Inertia": compute_inertia(X, lbl_s),
                            "ARI": float(adjusted_rand_score(y, lbl_s)),
                            "Silhouette": float(silhouette_score(X, lbl_s)),
                            "Violated_Pairs": vio_s,
                            "Runtime_s": float(out_soft.get("log", {}).get("total_runtime", rt_soft)),
                        })
                    else:
                        noise_runs.append({
                            "Setting": "Soft Constraints (Confidence-Weighted)",
                            "Noise_Lower_Bound_l": float(nl),
                            "Constraint_Pct": f"{int(round(float(pc)*100))}%",
                            "pc": pc,
                            "Seed": seed,
                            "Total_Pairs": total_pairs,
                            "Injected_False_Pairs": true_errors,
                            "Feasible": 0,
                            "Inertia": np.nan,
                            "ARI": np.nan,
                            "Silhouette": np.nan,
                            "Violated_Pairs": np.nan,
                            "Runtime_s": rt_soft,
                        })

    df_noise_detailed = pd.DataFrame(noise_runs)
    df_noise_detailed.to_csv(out_dir / "noise_experiment_detailed_runs.csv", index=False)
    df_no_const.to_csv(out_dir / "no_constraints_baseline_runs.csv", index=False)

    # Aggregate Summary by (Noise_Lower_Bound_l, Setting)
    summary_by_noise = (
        df_noise_detailed.groupby(["Noise_Lower_Bound_l", "Setting"], as_index=False)
        .agg(
            Runs=("Feasible", "count"),
            Feasible_Runs=("Feasible", "sum"),
            Feasibility_Rate_Pct=("Feasible", lambda s: round(s.mean() * 100.0, 2)),
            Mean_Injected_Errors=("Injected_False_Pairs", lambda s: round(s.mean(), 2)),
            Mean_ARI=("ARI", lambda s: round(s.mean(), 4) if s.notna().any() else np.nan),
            Std_ARI=("ARI", lambda s: round(s.std(), 4) if s.notna().sum() > 1 else np.nan),
            Mean_Inertia=("Inertia", lambda s: round(s.mean(), 4) if s.notna().any() else np.nan),
            Mean_Silhouette=("Silhouette", lambda s: round(s.mean(), 4) if s.notna().any() else np.nan),
            Mean_Violated_Pairs=("Violated_Pairs", lambda s: round(s.mean(), 2) if s.notna().any() else np.nan),
            Mean_Runtime_s=("Runtime_s", lambda s: round(s.mean(), 4)),
        )
    )

    # Prepend No-Constraints Baseline row
    nc_summary = pd.DataFrame([{
        "Noise_Lower_Bound_l": "Baseline (No Constraints)",
        "Setting": "No Constraints",
        "Runs": len(df_no_const),
        "Feasible_Runs": int(df_no_const["Feasible"].sum()),
        "Feasibility_Rate_Pct": 100.0,
        "Mean_Injected_Errors": 0.0,
        "Mean_ARI": round(float(df_no_const["ARI"].mean()), 4),
        "Std_ARI": round(float(df_no_const["ARI"].std()), 4),
        "Mean_Inertia": round(float(df_no_const["Inertia"].mean()), 4),
        "Mean_Silhouette": round(float(df_no_const["Silhouette"].mean()), 4),
        "Mean_Violated_Pairs": 0.0,
        "Mean_Runtime_s": round(float(df_no_const["Runtime_s"].mean()), 4),
    }])

    df_final_noise_table = pd.concat([nc_summary, summary_by_noise], ignore_index=True)
    df_final_noise_table.to_csv(out_dir / "noise_experiment_summary_table.csv", index=False)

    print("\n[+] MAIN EXPERIMENT SUMMARY TABLE (FEASIBILITY & QUALITY UNDER NOISE):")
    print(df_final_noise_table.to_string(index=False))
    print("\n" + "=" * 95)
    print(f"[+] ALL THESIS TABLES & LOGS SAVED TO: '{out_dir.resolve()}'")
    print("=" * 95)


if __name__ == "__main__":
    main()