# Evaluating PCCC under Pairwise Constraint Noise — Thesis Reproducibility Guide

**Author:** Douglas Kojo Kumi Koomson  
**Lab:** Reliability and Risk Engineering (RRE), ETH Zurich  
**Repository & Branch:** `https://github.com/koomsondouglas77/2023.0419/tree/Douglas-Thesis`  

This repository contains the solver implementation, experimental runners, generated CSV datasets, and figure scripts supporting the Master Thesis *"Evaluating PCCC under Pairwise Constraint Noise"*.

---

## 1. Summary of Final Revisions

1. **TERNA Pairwise Weights & Cross-Cause Conflict Metrics:**
   * All TERNA Soft Clique runs use uniform unit Must-Link weights ($w_{ij}^{\mathrm{ML}} = 1.0$) and unit Cannot-Link weights ($w_{ij}^{\mathrm{CL}} = 1.0$) at penalty multiplier $\lambda = 2.50$ ($P = \lambda \cdot \mathrm{SSE}_0 / N$).
   * Regenerated cross-cause Cannot-Link conflict results from CSV confirm that at full injection ($\rho_{\mathrm{CL}} = 100\%$, $271$ Cannot-Link pairs), **$63$ of $271$ Cannot-Links are satisfied ($23.25\%$)** with a solver runtime of **$8.81\,\mathrm{s}$**.
   * Outer block-coordinate refinement converges to a local stationary point rather than a global optimum.
2. **Noise Benchmark Feasibility & Conditional ARI Comparison (*Appendicitis*):**
   * Feasibility is reported across all $12$ runs per noise lower bound $l \in \{0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$ ($72$ runs per formulation; $144$ total).
   * Partition recovery ($\mathrm{ARI}$) is compared strictly on the matched subset where both Hard and Soft PCCC returned feasible partitions ($N = 6$ runs at $p_c \in \{5\%, 10\%\}$ for $l \le 0.90$; $N = 12$ runs at $l = 1.00$). At $l = 0.70$, Hard PCCC averages **$0.2970$** vs. Soft PCCC **$0.2279$** across the same six runs.
3. **Key Replication & Event-Coherence Findings:**
   * On the noise-free *Appendicitis* benchmark, the **best of three seeds** (`Seeds 24, 26, 30`) matches the published benchmark inertia within $\pm 0.001\%$ at every constraint level ($p_c \in \{5\%, 10\%, 15\%, 20\%\}$).
   * On the 2022 TERNA transmission outage cohort ($N = 3{,}174$ records, $642$ multi-row events), Soft Clique PCCC ($\lambda = 2.50$) keeps **$636$ of $642$ multi-row events intact ($99.07\%$)**, compared with **$571$ of $642$ ($88.94\%$)** without constraints.

---

## 2. Table-to-CSV Mapping

### Stage I: UCI *Appendicitis* Benchmark ($N = 106$, $d = 7$, $K = 2$)
* **Runner Script:** `run_thesis_experiments.py`
* **Core Model Settings:** Squared Euclidean assignment metric (`metric='squared_euclidean'`), $K = 2$, $T_{\max} = 15$, seeds $\in \{24, 26, 30\}$, $5$ $k$-means++ restarts per seed, $P = \mathrm{SSE}_0 / N$ for Soft PCCC.

| Thesis Table | Description | Primary CSV File(s) | Detailed / Log CSV File(s) |
| :--- | :--- | :--- | :--- |
| **Table 4.1** | Per-seed exact hard-constraint replication ($p_c \in \{0\%, 5\%, 10\%, 15\%, 20\%\}$, Seeds 24, 26, 30) | `results/thesis_experiments/table6_all_12_runs.csv`<br>`results/thesis_experiments/no_constraints_baseline_runs.csv` | `results/thesis_experiments/logs/table6_sqeuc_cs{0.05,0.1,0.15,0.2}_seed{24,26,30}.csv` |
| **Table 4.2** | Summary of best-of-3 seeds vs. published Table 6 benchmarks (Baumann & Hochbaum, 2024) | `results/thesis_experiments/table6_summary_sqeuclidean.csv`<br>`results/thesis_experiments/no_constraints_baseline_runs.csv` | `results/thesis_experiments/table6_all_12_runs.csv` |
| **Table 4.3** | Hard vs. Soft PCCC feasibility and matched-subset $\mathrm{ARI}$ across noise bounds $l \in [0.5, 1.0]$ ($144$ runs) | `results/thesis_experiments/noise_experiment_summary_table.csv`<br>`results/thesis_experiments/no_constraints_baseline_runs.csv` | `results/thesis_experiments/noise_experiment_detailed_runs.csv` |

### Stage II: TERNA National Power System Outage Dataset (2022 Cohort $N = 3{,}174$; Full Archive $N = 40{,}527$)
* **Runner Scripts:** `my work/DATASET 2/national/apply_log_transform.py`, `step2_linear_baseline.py`, `step2_log1p_benchmark.py`, `step3_power_cluster_grouping.py`
* **Core Model Settings:** $K = 4$, features $[\mathrm{PI}\,(\mathrm{MW}),\, D\,(\mathrm{s}),\, E_{\mathrm{loss}}\,(\mathrm{MWh}),\, V\,(\mathrm{kV})]$, signed $\operatorname{sign}(x)\ln(1+|x|)$ + MinMax $[0,1]$ scaling (`Log1p-All4`), unit edge weights ($w_{ij}^{\mathrm{ML}} = w_{ij}^{\mathrm{CL}} = 1.0$), calibrated penalty multiplier $\lambda = 2.50$, seed $42$.

| Thesis Table | Description | 2022 Cohort CSV (`N = 3,174`) | Full Archive CSV (`2008–2022`, `N = 40,527`) |
| :--- | :--- | :--- | :--- |
| **Table 3.1** | Structural composition of the TERNA dataset & derived Must-Link / cross-cause pairs | `my work/DATASET 2/national/event_id_mapping_2022_clean.csv` | `my work/DATASET 2/national/final_event_id_mapped.csv`<br>`my work/DATASET 2/national/event_id_mapping_clean.csv` |
| **Table 3.2** | Summary quantiles and skewness before and after signed `Log1p` transformation | `my work/DATASET 2/national/event_id_mapping_2022_clean.csv` | `my work/DATASET 2/national/final_event_id_mapped.csv` |
| **Table 4.4** | Structural summary of the 2022 TERNA cohort ($1{,}651$ events; $642$ multi-row events) | `my work/DATASET 2/national/event_id_mapping_2022_clean.csv` | — |
| **Table 4.5** | Feature transformation sensitivity under **MinMax $[0, 1]$** scaling | `my work/DATASET 2/national/step2_linear_baseline_2022.csv`<br>`my work/DATASET 2/national/step2_log1p_benchmark_2022.csv` | `my work/DATASET 2/national/step2_linear_baseline_full.csv`<br>`my work/DATASET 2/national/step2_log1p_benchmark_full.csv` |
| **Table 4.6** | Feature transformation comparison under **Z-Score** standardisation | `my work/DATASET 2/national/step2_linear_baseline_2022.csv`<br>`my work/DATASET 2/national/step2_log1p_benchmark_2022.csv` | `my work/DATASET 2/national/step2_linear_baseline_full.csv`<br>`my work/DATASET 2/national/step2_log1p_benchmark_full.csv` |
| **Table 4.7** | Penalty multiplier ($\lambda$) and topology trade-off (Unconstrained, Soft Clique, Cascade-Star, Hybrid, Hard Clique) | `my work/DATASET 2/national/step2_log1p_benchmark_2022.csv` | `my work/DATASET 2/national/step2_log1p_benchmark_full.csv` |
| **Table 4.8** | Solver feasibility & inertia under cross-cause Cannot-Link injection ($\rho_{\mathrm{CL}} \in [0\%, 100\%]$) | `my work/DATASET 2/national/step3_cross_cause_cl_feasibility_2022.csv` | `my work/DATASET 2/national/step3_cross_cause_cl_feasibility_full.csv` |
| **Table 4.9** | Soft PCCC ($\lambda = 2.50$) distortion, satisfaction, cohesion & runtime across $\rho_{\mathrm{CL}}$ | `my work/DATASET 2/national/step3_cross_cause_cl_feasibility_2022.csv` | `my work/DATASET 2/national/step3_cross_cause_cl_feasibility_full.csv` |
| **Operational Profiles & Event Audits** | $K = 4$ cluster profiles, cause composition, multi-row event intactness ($636/642$ vs. $571/642$), and cascade case studies | `my work/DATASET 2/national/step3_cluster_profiles_2022.csv`<br>`my work/DATASET 2/national/step3_row_assignments_2022.csv`<br>`my work/DATASET 2/national/step3_event_split_analysis_2022.csv`<br>`my work/DATASET 2/national/step3_top_events_grouping_2022.csv` | `my work/DATASET 2/national/step3_cluster_profiles_full.csv`<br>`my work/DATASET 2/national/step3_row_assignments_full.csv`<br>`my work/DATASET 2/national/step3_event_split_analysis_full.csv`<br>`my work/DATASET 2/national/step3_top_events_grouping_full.csv` |

---

## 3. Figure-to-CSV Mapping

All empirical figures are generated by `generate_thesis_figures.py` and saved under `results/figures/` (and copied to the LaTeX `Figures/` directory).

| Thesis Figure | File Name | Source CSV File(s) |
| :--- | :--- | :--- |
| **Figure 1.1** | `fig1_1_intro_schematic.pdf` | Conceptual schematic (no empirical CSV) |
| **Figure 1.2** | `fig1_2_experimental_pipeline.pdf` | Conceptual workflow diagram (no empirical CSV) |
| **Figure 2.1** | `fig2_1_constraint_graph_contraction.png` | Conceptual graph diagram (no empirical CSV) |
| **Figure 2.2** | `fig2_2_grid_markov_states.pdf` | Conceptual multi-state transition diagram (no empirical CSV) |
| **Figure 3.1** | `fig_clique_topology.pdf` | Conceptual Complete-Clique topology diagram |
| **Figure 3.2** | `fig_star_topology.pdf` | Conceptual Cascade-Star topology diagram |
| **Figure 4.1** | `fig5_iterative_convergence.png` | `results/thesis_experiments/logs/table6_sqeuc_cs{0.05,0.1,0.15,0.2}_seed{24,26,30}.csv` |
| **Figure 4.2** | `fig1_partition_recovery_ari.png` | `results/thesis_experiments/noise_experiment_detailed_runs.csv`<br>`results/thesis_experiments/no_constraints_baseline_runs.csv` |
| **Figure 4.3** | `fig8_silhouette_vs_ari.png` | `results/thesis_experiments/noise_experiment_detailed_runs.csv`<br>`results/thesis_experiments/no_constraints_baseline_runs.csv` |
| **Figure 4.4** | `fig_scaling_dots_linear_minmax_2022.pdf` | `my work/DATASET 2/national/step2_linear_baseline_2022.csv`<br>`my work/DATASET 2/national/event_id_mapping_2022_clean.csv` |
| **Figure 4.5** | `fig_scaling_dots_linear_zscore_2022.pdf` | `my work/DATASET 2/national/step2_linear_baseline_2022.csv`<br>`my work/DATASET 2/national/event_id_mapping_2022_clean.csv` |
| **Figure 4.6** | `fig_scaling_dots_log1p_minmax_2022.pdf` | `my work/DATASET 2/national/step3_row_assignments_2022.csv` |
| **Figure 4.7** | `fig_lambda_pareto_2022.pdf` | `my work/DATASET 2/national/step2_log1p_benchmark_2022.csv` |
| **Figure 4.8** | `fig_cluster_physical_profiles_2022.pdf` | `my work/DATASET 2/national/step3_row_assignments_2022.csv` |
| **Figure 4.9** | `fig_cluster_root_causes_2022.pdf` | `my work/DATASET 2/national/step3_row_assignments_2022.csv`<br>`my work/DATASET 2/national/step3_cluster_profiles_2022.csv` |
| **Figure 4.10** | `fig_event_splitting_audit_2022.pdf` | `my work/DATASET 2/national/step3_event_split_analysis_2022.csv` |
| **Figure 4.11** | `fig_unified_cascade_unconstrained_2022.pdf` | `my work/DATASET 2/national/step3_row_assignments_2022.csv`<br>`my work/DATASET 2/national/step3_top_events_grouping_2022.csv` |
| **Figure 4.12** | `fig_unified_cascade_soft_clique_2022.pdf` | `my work/DATASET 2/national/step3_row_assignments_2022.csv`<br>`my work/DATASET 2/national/step3_top_events_grouping_2022.csv` |
| **Figure 4.13** | `fig_cross_cause_feasibility_2022.pdf` | `my work/DATASET 2/national/step3_cross_cause_cl_feasibility_2022.csv` |

---

## 4. Reproducing the Experiments

```bash
# Stage I: UCI Appendicitis Table 6 replication & 144-run noise robustness matrix
python run_thesis_experiments.py

# Stage II: TERNA 2022 & Full Archive preprocessing, scaling, topology & cross-cause sweeps
python "my work/DATASET 2/national/apply_log_transform.py"
python "my work/DATASET 2/national/step2_linear_baseline.py"
python "my work/DATASET 2/national/step2_log1p_benchmark.py"
python "my work/DATASET 2/national/step3_power_cluster_grouping.py"

# Regenerate all thesis plots
python generate_thesis_figures.py
```