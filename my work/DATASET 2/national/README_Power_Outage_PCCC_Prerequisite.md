# Power Outage Case Study: Prerequisite Confirmation & Step 2 PCCC Benchmarks

## 1. Prerequisite Verification
- Source: National_dataset_updated_2008_2022.xlsx (2008-2022)
- Mapped files: event_id_mapping.csv and final_event_id_mapped.csv
- Total rows: 40,527 (0 null Unique Event Identifiers)
- Unique events: 20,980 (12,002 single-row m=1; 8,978 multi-row m>=2 covering 28,525 rows; max m=56 in event 2014-02#804)
- Pairwise graphs (Full): 53,716 Complete Clique pairs; 46,355 Cascade Initiator-Star pairs
- 2022 prototype: 3,174 rows, 1,651 unique events, 642 multi-row events, 4,835 clique pairs, 3,477 star pairs
- Mixed-cause events: 1,195 events (76 in 2022) mix different Main Cause labels under one Event ID, causing Hard ML + Hard Cause CL to be INFEASIBLE

## 2. Step 2 Key Results (K=4, Full 2008-2022, MinMax)
- Linear Unconstrained K-Means: SSE=49.91, Clique Sat=97.89%, Sil=0.8654, DBI=0.2385
- Linear Hard ML Only: SSE=75.12 (+50.50%), Clique Sat=100.00%, Sil=0.8337, DBI=0.2709
- Linear Hard ML + Cause CL: INFEASIBLE
- Log1p_All4 Unconstrained K-Means: SSE=946.37, Clique Sat=88.77%, Star Sat=89.48%, Sil=0.4259, DBI=0.9906
- Log1p_All4 Hard ML (Clique / Star): SSE=1049.64 (+10.91%), Clique Sat=100.00%, Sil=0.3815, DBI=1.0743
- Log1p_All4 Hard ML + Cause CL: INFEASIBLE
- Log1p_All4 Soft ML Clique (lambda=1.0): SSE=980.02 (+3.56%), Clique Sat=97.48%, Sil=0.4097, DBI=1.0179
- Log1p_All4 Soft ML Clique (lambda=2.5): SSE=1018.52 (+7.62%), Clique Sat=99.40%, Sil=0.3921, DBI=1.0499
- Log1p_All4 Hybrid HardCore+SoftClique (lambda=2.5): SSE=1005.49 (+6.25%), Clique Sat=97.64%, Sil=0.3995, DBI=1.0405, Time=7.96s

## 3. Regeneration Commands
- python my work/DATASET 2/national/apply_log_transform.py
- python my work/DATASET 2/national/step2_linear_baseline.py
- python my work/DATASET 2/national/step2_linear_baseline.py --scope full
- python my work/DATASET 2/national/step2_log1p_benchmark.py
- python my work/DATASET 2/national/step2_log1p_benchmark.py --scope full
