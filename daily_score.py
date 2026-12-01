"""Daily batch job: score one day of records and append alerts to the review table.

Usage:
  python daily_score.py --history history.csv --today today.csv --bundle model.joblib --db review.db
  python daily_score.py --retune feedback.csv --bundle model.joblib      # weekly threshold re-tune
feedback.csv needs columns: score, is_true (1 = reviewer marked true alert, 0 = false alarm)
"""
import argparse, json, joblib, pandas as pd
from anomaly_lib import score_day, write_review_table, retune, recent_alert_subs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history"); ap.add_argument("--today"); ap.add_argument("--bundle", required=True)
    ap.add_argument("--db", default="review.db"); ap.add_argument("--retune")
    a = ap.parse_args()
    bundle = joblib.load(a.bundle)
    if a.retune:                                   # weekly feedback loop
        fb = pd.read_csv(a.retune)
        new_thr, p, action = retune(fb, bundle["threshold"])
        print(json.dumps({"old_threshold": bundle["threshold"], "new_threshold": new_thr,
                          "tail_precision": round(p, 3), "action": action}))
        bundle["threshold"] = new_thr; joblib.dump(bundle, a.bundle); return
    hist = pd.read_csv(a.history, parse_dates=["date"]); today = pd.read_csv(a.today, parse_dates=["date"])
    recent = recent_alert_subs(a.db, today.date.max())
    rows = score_day(hist, today, bundle, recent=recent)
    write_review_table(rows, a.db)
    print(f"{len(today)} records scored, {len(rows)} alerts written to {a.db}")

if __name__ == "__main__":
    main()
