# Telecom Anomaly Detection System

Unsupervised anomaly detection for a fictional Thiruvananthapuram fibre broadband provider. It flags fraud-like behaviour, network faults and data errors in daily subscriber records, gives every alert a plain-language reason, and runs as a daily batch job with a review dashboard.

**Author:** Neha Maroju

> All data is synthetic (120,000 daily records, 2,000 subscribers x 60 days) with injected anomalies and benign look-alikes. Results demonstrate the method and are not a forecast of real-world accuracy.

## Approach
1. **Business definition** - what counts as an anomaly, false-alarm cost (Rs 75), value of a true catch (Rs 1,500), reviewer capacity (2% of records).
2. **Features** - deviation from each subscriber's rolling 14-day baseline, same-plan peer comparison, 7-day counts, zero-usage streak, rare category combinations.
3. **Models compared** - robust z-score baseline, Local Outlier Factor, Isolation Forest, autoencoder (MLP). Three deterministic data-quality rules run first (unknown tower ID, ported-out but active, recharge without circle code).
4. **Tuning** - 300 labelled cases across rank bands set the alert rate; precision measured at the top 1%.
5. **Explainability** - every alert has a reason code and sentence.
6. **Batch + feedback** - nightly scoring into a SQLite review table, HTML dashboard, weekly threshold re-tune from reviewer true/false marks.

## Key results (synthetic data)
| Criterion | Result |
|---|---|
| Precision at top 1% (target >= 60%) | 80.2% (rules + Isolation Forest) |
| Review workload vs manual | 2,400 alerts vs 6,000 (60% fewer), 79% of incidents found vs 24% |
| Alerts with an explanation | 100% |

Known weakness: plan-hopping incidents are mostly missed (20% recall); an explicit rule is the suggested fix. See `report/` for the full write-up, including two false-positive analyses.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook anomaly_detection_notebook.ipynb      # full pipeline with outputs

# daily batch scoring
python daily_score.py --history data/sample_history.csv --today data/sample_today.csv \
    --bundle model.joblib --db review.db

# rebuild the dashboard from the review table (last argument: threshold from config.json)
python build_dashboard.py review.db dashboard.html 0.98

# weekly threshold re-tune from reviewer feedback (CSV columns: score, is_true)
python daily_score.py --retune feedback.csv --bundle model.joblib
```
Open `dashboard.html` in a browser; reviewers mark alerts True alert / False alarm and can download the feedback CSV.

## Files
| File | Purpose |
|---|---|
| `anomaly_lib.py` | Data generator, rules, features, models, reason codes, thresholds, retune |
| `daily_score.py` | Daily batch scoring and weekly retune CLI |
| `build_dashboard.py`, `dashboard.html` | Dashboard generator and generated page |
| `anomaly_detection_notebook.ipynb` | End-to-end analysis with outputs |
| `model.joblib`, `config.json`, `review.db` | Trained bundle, settings, sample review table |
| `data/` | Sample history and one day of records for the batch job |
| `report/` | Project report (Word) |
