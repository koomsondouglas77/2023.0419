# Step 3: Power-Outage Cluster Profiles, Event Grouping & Cross-Cause Feasibility Analysis

**Author:** Douglas  
**Branch:** `Douglas-Thesis`  
**Directory:** `my work/DATASET 2/national/`  
**Generator Script:** `step3_power_cluster_grouping.py`  
**Input Dataset:** `final_event_id_mapped.csv` (`Log1p_All4` scaled with `MinMax [0, 1]`, $K = 4$)

---

## 1. Overview of Step 3 Output Files

Running `step3_power_cluster_grouping.py` across both scopes (`2022` prototype: `3,174` rows / `1,651` events; `full` `2008–2022` dataset: `40,527` rows / `20,980` events) generates **10 CSV files** (5 per scope):

| File Name (`<scope>` $\in \{\texttt{2022}, \texttt{full}\}$) | What It Represents |
| :--- | :--- |
| **`step3_cluster_profiles_<scope>.csv`** | Operational and domain composition profiles across canonicalized clusters `0..3` (ordered by ascending median `EnergyLoss(MWh)`), comparing Unconstrained K-Means, Soft ML (`lambda=1.0`, `2.5`), Cascade-Star Soft ML, Hybrid, and Hard ML. |
| **`step3_event_split_analysis_<scope>.csv`** | Audit of how many multi-row events ($m \ge 2$) remain completely intact in a single cluster versus split across multiple clusters, stratified by homogeneous-cause events, mixed-cause events (`Same event & Different Cause`), and cascades. |
| **`step3_top_events_grouping_<scope>.csv`** | Granular cluster-by-cluster breakdown (`C0/C1/C2/C3` row counts) for the 10 largest multi-asset disturbance events (including `2014-02#804` with $m = 56$ rows), showing how Soft and Hybrid regimes selectively split heterogeneous cascades while Hard ML forces all rows together. |
| **`step3_cross_cause_cl_feasibility_<scope>.csv`** | Controlled constraint-conflict sweep injecting $0\%, 1\%, 5\%, 10\%, 25\%, 100\%$ of cross-cause same-event pairs (`9,940` pairs in `full`; `409` non-core / `262` cross-cause pairs in `2022`) as **Hard Cannot-Links** vs. **Soft Cannot-Links**, contrasting solver feasibility (`OPTIMAL` vs. `INFEASIBLE`), $\text{SSE}$ distortion, and constraint satisfaction. |
| **`step3_row_assignments_<scope>.csv`** | Row-level cluster assignments (`0..3`) for all `40,527` (`full`) or `3,174` (`2022`) outage records across every benchmarked regime, linked to `processed_row_idx` and `Unique_Event_Identifier` for downstream plotting and inspection. |

---

## 2. Complete Column Dictionary

### A. `step3_cluster_profiles_<scope>.csv`

| Column | Type | Description |
| :--- | :--- | :--- |
| `regime` | `string` | Clustering regime identifier (`0_Unconstrained`, `2a_Soft_Clique_lam1.0`, `2a_Soft_Clique_lam2.5`, `2b_Soft_Star_lam2.5`, `3a_Hybrid_lam2.5`, `1a_Hard_ML_Clique`). |
| `cluster_id` | `int` | Canonicalized cluster index (`0` to `3`), ordered by ascending `median_energy_mwh` (tie-broken by `median_pi_mw`) so cluster numbers represent consistent severity tiers across regimes. |
| `n_rows` | `int` | Total number of failure records assigned to `cluster_id`. |
| `pct_rows` | `float` | Percentage of total dataset records assigned to `cluster_id`. |
| `n_unique_events` | `int` | Number of distinct `Unique Event Identifier` values present in `cluster_id`. |
| `median_pi_mw` | `float` | Median interrupted active power (`PI (MW) \| Iterrupted Power (MW)`) in MW within `cluster_id`. |
| `mean_pi_mw` | `float` | Mean interrupted active power in MW within `cluster_id`. |
| `median_dur_sec` | `float` | Median outage restoration duration (`DurationSec`) in seconds within `cluster_id`. |
| `median_dur_hr` | `float` | Median outage restoration duration in hours (`median_dur_sec / 3600`). |
| `median_energy_mwh` | `float` | Median energy not supplied (`EnergyLoss(MWh)`) in MWh within `cluster_id`. |
| `mean_energy_mwh` | `float` | Mean energy not supplied in MWh within `cluster_id`. |
| `median_voltage_kv` | `float` | Median nominal voltage level (`Source main voltage of power outage (kV)`) in kV within `cluster_id`. |
| `pct_single` | `float` | Percentage of cluster rows classified as `Single` isolated disturbances. |
| `pct_common_cause` | `float` | Percentage of cluster rows classified as `Common Cause` disturbances. |
| `pct_cascade` | `float` | Percentage of cluster rows classified as `Cascade` disturbances. |
| `top_cause` | `string` | Most frequent `Main Cause` category within `cluster_id`. |
| `top_cause_pct` | `float` | Cluster purity (%) with respect to `top_cause`. |
| `pct_weather` | `float` | Percentage of cluster rows attributed to `Weather Related`. |
| `pct_grid_instab` | `float` | Percentage of cluster rows attributed to `Grid instability`. |

---

### B. `step3_event_split_analysis_<scope>.csv`

| Column | Type | Description |
| :--- | :--- | :--- |
| `regime` | `string` | Clustering regime evaluated. |
| `event_subset` | `string` | Multi-row event cohort: `All_MultiRow_Events` ($m \ge 2$), `Homogeneous_Cause_Events` (all rows share one `Main Cause`), `Mixed_Cause_Events` (multiple `Main Cause` labels under one Event ID), or `Cascade_Events` (events containing at least one `Cascade` record). |
| `n_events` | `int` | Total number of multi-row events in `event_subset`. |
| `n_intact_events` | `int` | Number of events whose rows were all placed into the exact same cluster (`n_clusters == 1`). |
| `n_split_events` | `int` | Number of events whose rows were partitioned across two or more clusters (`n_clusters > 1`). |
| `pct_intact` | `float` | Percentage of multi-row events kept intact (`100 * n_intact_events / n_events`). |
| `pct_split` | `float` | Percentage of multi-row events split across clusters (`100 * n_split_events / n_events`). |

---

### C. `step3_top_events_grouping_<scope>.csv`

| Column | Type | Description |
| :--- | :--- | :--- |
| `event_id` | `string` | `Unique Event Identifier` of the multi-row event (ranked by descending row count $m$, then total `EnergyLoss(MWh)`). |
| `m_rows` | `int` | Total number of component/user failure records belonging to `event_id`. |
| `n_distinct_causes` | `int` | Number of distinct `Main Cause` labels recorded across the rows of `event_id`. |
| `causes` | `string` | Semicolon-delimited list of all distinct `Main Cause` labels occurring in `event_id`. |
| `tot_energy_mwh` | `float` | Sum of `EnergyLoss(MWh)` across all rows in `event_id`. |
| `<regime>_C0_C1_C2_C3` | `string` | Slash-delimited row counts assigned to canonical clusters `C0/C1/C2/C3` under `<regime>` (e.g., `0/2/15/39` shows 39 rows in Cluster 3, 15 in Cluster 2, and 2 in Cluster 1). |

---

### D. `step3_cross_cause_cl_feasibility_<scope>.csv`

| Column | Type | Description |
| :--- | :--- | :--- |
| `cl_inject_pct` | `float` | Percentage (`0.0`, `1.0`, `5.0`, `10.0`, `25.0`, `100.0`) of cross-cause same-event pairs injected as Cannot-Links. |
| `n_cross_cause_cl` | `int` | Exact count of cross-cause pairs enforced as Cannot-Links at `cl_inject_pct`. |
| `setting` | `string` | Constraint enforcement model: `Hard_ML_plus_Hard_CauseCL` vs. `Soft_ML_plus_Soft_CauseCL_lam2.5`. |
| `status` | `string` | Solver termination status (`OPTIMAL` or `INFEASIBLE`). |
| `sse` | `float` | Full-space within-cluster sum of squared Euclidean distances ($\text{SSE}$); `NaN` when `INFEASIBLE`. |
| `delta_sse_pct` | `float` | Percentage increase in $\text{SSE}$ relative to unconstrained K-Means ($\text{SSE}_0$). |
| `clique_vio` | `int` | Number of violated same-event Complete-Clique Must-Link pairs. |
| `clique_sat_pct` | `float` | Percentage of same-event Complete-Clique Must-Link pairs satisfied. |
| `cl_vio` | `int` | Number of violated cross-cause Cannot-Link pairs (pairs placed in the same cluster despite conflicting causes). |
| `cl_sat_pct` | `float` | Percentage of injected cross-cause Cannot-Link pairs satisfied (`NaN` when `n_cross_cause_cl == 0`). |
| `sil` | `float` | Mean Silhouette Score on the scaled `Log1p_All4` feature space. |
| `dbi` | `float` | Davies–Bouldin Index (lower values indicate better cluster separation). |
| `time_s` | `float` | Wall-clock solver runtime in seconds. |

---

### E. `step3_row_assignments_<scope>.csv`

| Column | Type | Description |
| :--- | :--- | :--- |
| `processed_row_idx` | `int` | Zero-based row index matching `event_id_mapping.csv` and `final_event_id_mapped.csv`. |
| `Unique_Event_Identifier` | `string` | Stable physical event identifier linking rows belonging to the same disturbance. |
| `Year` | `int` | Calendar year of the outage record (`2008`–`2022`). |
| `Type_clean` | `string` | Normalized disturbance progression category (`Single`, `Common Cause`, `Cascade`, `Other`). |
| `Main_Cause` | `string` | Harmonized TERNA / AEEG main cause category. |
| `PI_MW` | `float` | Raw interrupted active power in MW (`PI (MW) \| Iterrupted Power (MW)`). |
| `EnergyLoss_MWh` | `float` | Raw energy not supplied in MWh (`EnergyLoss(MWh)`). |
| `cluster_<regime>` | `int` | Canonicalized cluster label (`0`, `1`, `2`, or `3`) assigned to the row under `<regime>`. |

---

## 3. Regeneration Commands (Clean Checkout)

```powershell
python "my work/DATASET 2/national/step3_power_cluster_grouping.py"
python "my work/DATASET 2/national/step3_power_cluster_grouping.py" --scope full
```