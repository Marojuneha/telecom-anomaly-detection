"""Telecom Anomaly Detection - shared library.
Fictional Thiruvananthapuram fibre broadband provider. Data is synthetic."""
import json, math, sqlite3
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor

PLANS = ["Basic 100", "Standard 300", "Premium 500", "Business 1000"]
PLAN_GB = {"Basic 100": 8, "Standard 300": 20, "Premium 500": 45, "Business 1000": 90}
PLAN_PRICE = {"Basic 100": 399, "Standard 300": 599, "Premium 500": 799, "Business 1000": 1299}
AREAS = ["Technopark", "Kazhakkoottam", "Pattom", "Vattiyoorkavu",
         "Nemom", "Neyyattinkara", "Attingal", "Kovalam"]
MASTER_TOWERS = {f"TVM{i:03d}" for i in range(1, 61)}
FEATURES = ["usage_dev_z", "usage_peer_z", "complaints_7d", "plan_extra",
            "recharge_extra", "zero_run", "combo_rarity"]

# ------------------------------------------------------------------ data
def make_data(n_subs=2000, n_days=60, seed=7):
    """Synthetic daily subscriber records with injected anomalies and benign look-alikes."""
    rng = np.random.default_rng(seed)
    subs = pd.DataFrame({
        "subscriber_id": [f"S{i:05d}" for i in range(n_subs)],
        "plan": rng.choice(PLANS, n_subs, p=[.35, .35, .20, .10]),
        "area_i": rng.integers(0, len(AREAS), n_subs),
        "mult": rng.lognormal(0, 0.25, n_subs),
        "rday": rng.integers(0, 30, n_subs)})
    subs["area"] = [AREAS[i] for i in subs.area_i]
    subs["tower_id"] = [f"TVM{i*7 + rng.integers(1, 8):03d}" for i in subs.area_i]
    dates = pd.date_range("2026-09-01", periods=n_days)
    df = subs.loc[subs.index.repeat(n_days)].reset_index(drop=True)
    df["date"] = np.tile(dates, n_subs); df["d"] = np.tile(np.arange(n_days), n_subs)
    n = len(df)
    wk = 1 + 0.15 * (df.date.dt.dayofweek >= 5)
    df["usage_gb"] = df.plan.map(PLAN_GB) * df.mult * wk * rng.lognormal(0, 0.22, n)
    df["complaints"] = rng.poisson(0.03, n)
    df["plan_change"] = rng.binomial(1, 0.003, n)
    df["recharge_count"] = (df.d % 30 == df.rday).astype(int)
    df["recharge_amt"] = df.recharge_count * df.plan.map(PLAN_PRICE)
    df["circle_code"] = "KL"; df["status"] = "active"; df["porting_status"] = "none"
    df["label"] = 0; df["anomaly_type"] = "none"
    df = df.sort_values(["subscriber_id", "d"]).reset_index(drop=True)
    idx = lambda k, pool=None: rng.choice(pool if pool is not None else n, k, replace=False)

    # ---- benign look-alikes (label 0): reviewers should mark these as false alarms
    fest = np.where(df.d.isin([14, 15]) & df.subscriber_id.isin(subs.subscriber_id.sample(frac=.25, random_state=1)))[0]
    df.loc[fest, "usage_gb"] *= 1.7; df.loc[fest, "anomaly_type"] = "festival_spike"
    wfh_subs = subs.subscriber_id.sample(frac=.03, random_state=2)
    wfh = np.where(df.subscriber_id.isin(wfh_subs) & (df.d >= 35))[0]
    df.loc[wfh, "usage_gb"] *= 2.0; df.loc[wfh, "anomaly_type"] = "wfh_step_up"
    for i in idx(120):
        df.loc[i, "tower_id"] = rng.choice(["TVM061", "TVM062"]); df.loc[i, "anomaly_type"] = "new_tower"
    rech = np.where(df.recharge_count > 0)[0]
    for i in rng.choice(np.where(df.recharge_count == 0)[0], 100, replace=False):
        df.loc[i, "circle_code"] = None   # null circle on non-recharge rows is harmless

    # ---- true anomalies (label 1). An 'incident' is one real-world problem that can span several days.
    df["incident"] = -1; ctr = [0]; sid_arr = df.subscriber_id.values
    same = lambda i, j: j < n and sid_arr[i] == sid_arr[j]
    def mark(rows, kind, group=False):
        rows = list(rows)
        df.loc[rows, "label"] = 1; df.loc[rows, "anomaly_type"] = kind
        if group: df.loc[rows, "incident"] = ctr[0]; ctr[0] += 1
        else: df.loc[rows, "incident"] = np.arange(ctr[0], ctr[0] + len(rows)); ctr[0] += len(rows)
    r = idx(400); df.loc[r, "usage_gb"] *= rng.uniform(5, 10, 400); mark(r, "usage_spike")
    for i in idx(90, np.where(df.d.values < n_days - 6)[0]):
        if not same(i, i + 5): continue
        df.loc[[i, i + 1, i + 2], "usage_gb"] = rng.uniform(0, 0.4)
        df.loc[[i, i + 1, i + 2], "complaints"] += rng.poisson(2, 3) + 1
        mark(range(i, i + 6), "outage", True)          # complaint window keeps the incident open
    for i in idx(50, np.where(df.d.values < n_days - 8)[0]):
        if not same(i, i + 7): continue
        df.loc[[i, i + 1, i + 3, i + 4], "plan_change"] = 1
        mark(range(i + 3, i + 8), "plan_hopping", True)  # >=3 changes inside a 7-day window
    for j in idx(120, rech):
        c = rng.integers(4, 9); df.loc[j, "recharge_count"] = c; df.loc[j, "recharge_amt"] = c * rng.integers(100, 300)
        mark([k for k in range(j, j + 7) if same(j, k)], "recharge_burst", True)
    r = idx(300)
    df.loc[r, "tower_id"] = [rng.choice(["TVM0X7", "TVM999", "TWM012", "TVM-33", "T0M044", "TVM1O5"]) for _ in r]
    mark(r, "bad_tower_id")
    r = idx(250); df.loc[r, "porting_status"] = "ported_out"; mark(r, "ported_out_active")
    r = rng.choice(rech, 150, replace=False)
    df.loc[r, "circle_code"] = None; mark(r, "missing_circle")
    return df.drop(columns=["mult", "rday", "area_i"])

# ------------------------------------------------------------ rules (data quality)
def dq_rules(df):
    """Deterministic checks. Returns (flag, text) per row; always explainable."""
    bad_tower = ~df.tower_id.isin(MASTER_TOWERS)
    ported = (df.porting_status == "ported_out") & (df.status == "active")
    no_circle = (df.recharge_count > 0) & df.circle_code.isna()
    text = np.where(bad_tower, "Tower ID '" + df.tower_id.astype(str) + "' is not in the master tower list",
           np.where(ported, "Subscriber has ported out but the account is still marked active",
           np.where(no_circle, "Recharge record is missing its circle code", "")))
    return (bad_tower | ported | no_circle).values, text

# ---------------------------------------------------------------- features
def build_features(df):
    """Behavioural features. df must hold >= 14 days history per subscriber for stable baselines."""
    df = df.sort_values(["subscriber_id", "date"]).reset_index(drop=True).copy()
    sid = df.subscriber_id
    df["lu"] = np.log1p(df.usage_gb)
    sh = df.groupby(sid)["lu"].shift(1)
    roll = sh.groupby(sid).rolling(14, min_periods=5)
    mu = roll.mean().reset_index(level=0, drop=True).sort_index()
    sd = roll.std().reset_index(level=0, drop=True).sort_index().clip(lower=0.15)
    df["base_gb"] = np.expm1(mu)
    df["usage_dev_z"] = ((df.lu - mu) / sd).fillna(0).clip(-15, 15)
    g = df.groupby(["plan", "date"])["lu"]
    med = g.transform("median"); mad = (df.lu - med).abs().groupby([df.plan, df.date]).transform("median")
    df["usage_peer_z"] = ((df.lu - med) / (1.4826 * mad + 0.05)).clip(-15, 15)
    for col, name, w in [("complaints", "complaints_7d", 7), ("plan_change", "plan_changes_7d", 7),
                         ("recharge_count", "recharge_count_7d", 7)]:
        df[name] = df.groupby(sid)[col].rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).sort_index()
    df["recharge_today"] = df.recharge_count
    df["plan_extra"] = (df.plan_changes_7d - 1).clip(lower=0)        # one plan change / one recharge a week is normal
    df["recharge_extra"] = (df.recharge_count_7d - 1).clip(lower=0)
    low = (df.usage_gb < 0.1 * df.plan.map(PLAN_GB))
    grp = (~low).groupby(sid).cumsum()
    df["zero_run"] = low.groupby([sid, grp]).cumsum()
    key = (df.plan + "|" + df.status + "|" + df.porting_status + "|" + df.tower_id.isin(MASTER_TOWERS).astype(str)
           + "|" + df.circle_code.notna().astype(str))
    freq = key.map(key.value_counts(normalize=True))
    df["combo_rarity"] = -np.log(freq)
    return df

# ------------------------------------------------------- scaling & models
def fit_scaler(X):
    med = X.median(); mad = 1.4826 * (X - med).abs().median()
    scale = np.maximum(mad, X.std()).replace(0, 1.0)
    return {"med": med.to_dict(), "scale": scale.to_dict()}

def scale(X, sc, clip=20):
    return ((X[FEATURES] - pd.Series(sc["med"])) / pd.Series(sc["scale"])).clip(-clip, clip)

def robust_z_score(Z):               # naive baseline: worst single feature
    return Z.abs().max(axis=1).values

def fit_models(Z, seed=0, names=("iforest", "ae", "lof"), contamination="auto"):
    rng = np.random.default_rng(seed); M = {}
    if "iforest" in names:
        M["iforest"] = IsolationForest(n_estimators=200, max_samples=512, contamination=contamination,
                                       random_state=seed).fit(Z.values)
    if "lof" in names:
        sub = Z.iloc[rng.choice(len(Z), min(15000, len(Z)), replace=False)].values
        M["lof"] = LocalOutlierFactor(n_neighbors=30, novelty=True).fit(sub)
    if "ae" in names:
        sub = Z.iloc[rng.choice(len(Z), min(30000, len(Z)), replace=False)].clip(-8, 8).values
        M["ae"] = MLPRegressor(hidden_layer_sizes=(6, 3, 6), max_iter=80, random_state=seed).fit(sub, sub)
    return M

def raw_scores(M, Z):
    out = {}
    if "iforest" in M: out["iforest"] = -M["iforest"].score_samples(Z.values)
    if "lof" in M: out["lof"] = -M["lof"].score_samples(Z.values)
    if "ae" in M:
        c = Z.clip(-8, 8).values; out["ae"] = ((M["ae"].predict(c) - c) ** 2).mean(axis=1)
    return out

def pct_rank(ref_sorted, s):         # percentile of s within reference distribution
    return np.searchsorted(ref_sorted, s) / len(ref_sorted)

# ---------------------------------------------------------- evaluation
def precision_at(score, label, frac=0.01):
    k = max(1, int(len(score) * frac)); top = np.argsort(-score)[:k]
    return float(np.mean(label[top])), float(np.sum(label[top]) / max(1, label.sum()))

# ----------------------------------------------------------- reason codes
REASON_LABEL = {"usage_dev_z": "USAGE_VS_OWN_NORMAL", "usage_peer_z": "USAGE_VS_PEERS",
                "complaints_7d": "COMPLAINTS_SURGE", "plan_changes_7d": "PLAN_HOPPING",
                "recharge_count_7d": "RECHARGE_BURST", "recharge_today": "RECHARGE_BURST",
                "plan_extra": "PLAN_HOPPING", "recharge_extra": "RECHARGE_BURST",
                "zero_run": "NO_USAGE_WHILE_ACTIVE", "combo_rarity": "UNUSUAL_ACCOUNT_COMBINATION"}

def reason_text(r, feat):
    feat = {"plan_extra": "plan_changes_7d", "recharge_extra": "recharge_count_7d"}.get(feat, feat)
    if feat == "usage_dev_z":
        if r.usage_dev_z > 0:
            return f"Used {r.usage_gb:.0f} GB today against a usual ~{r.base_gb:.0f} GB for this subscriber"
        return f"Used only {r.usage_gb:.1f} GB today against a usual ~{r.base_gb:.0f} GB for this subscriber"
    if feat == "usage_peer_z":
        d = "far more" if r.usage_peer_z > 0 else "far less"
        return f"Uses {d} data than other {r.plan} subscribers on the same day ({r.usage_gb:.0f} GB)"
    if feat == "zero_run":
        return f"Almost no data use for {int(r.zero_run)} day(s) while the account is active - possible line fault"
    if feat == "complaints_7d":
        return f"{int(r.complaints_7d)} network complaints in the last 7 days"
    if feat == "plan_changes_7d":
        return f"Plan changed {int(r.plan_changes_7d)} times in the last 7 days"
    if feat in ("recharge_count_7d", "recharge_today"):
        return f"{int(r.recharge_count_7d)} recharges in the last 7 days ({int(r.recharge_today)} today)"
    return f"Unusual combination of account details (plan {r.plan}, status {r.status}, porting {r.porting_status})"

TRIGGER_ORDER = ["zero_run", "usage_dev_z", "plan_changes_7d", "recharge_count_7d",
                 "complaints_7d", "usage_peer_z", "combo_rarity"]

def triggered(r):
    """Business-readable triggers, in priority order (thresholds agreed with the reviewers)."""
    t = []
    if r.zero_run >= 1: t.append("zero_run")
    if abs(r.usage_dev_z) >= 5 and not (r.zero_run >= 1 and r.usage_dev_z < 0): t.append("usage_dev_z")
    if r.plan_changes_7d >= 3: t.append("plan_changes_7d")
    if r.recharge_count_7d >= 3: t.append("recharge_count_7d")
    if r.complaints_7d >= 4: t.append("complaints_7d")
    if abs(r.usage_peer_z) >= 6 and not t[:1] == ["zero_run"] and "usage_dev_z" not in t: t.append("usage_peer_z")
    if r.combo_rarity >= 6: t.append("combo_rarity")
    return t

def explain(df, Z, flagged_idx, rule_flag, rule_txt):
    """Plain-language reason per flagged row: rule text, or the highest-priority trigger (plus one 'also')."""
    codes, texts = [], []
    for i in flagged_idx:
        r = df.iloc[i]
        if rule_flag[i]:
            codes.append("DATA_QUALITY_RULE"); texts.append(rule_txt[i]); continue
        t = triggered(r)
        if not t:                                   # fallback: most deviant feature
            t = [Z.iloc[i].abs().idxmax()]
        txt = reason_text(r, t[0]); code = REASON_LABEL[t[0]]
        if len(t) > 1 and REASON_LABEL[t[1]] != code:
            second = reason_text(r, t[1]); txt += "; also: " + second[0].lower() + second[1:]
        codes.append(code); texts.append(txt)
    return codes, texts

# ----------------------------------------------- incident de-duplication & queue metrics
def dedupe_scores(f, score, pool_frac=0.08, window=7):
    """Keep the first alert per subscriber per 7-day window; later repeats are pushed out of the queue."""
    s = np.asarray(score, float).copy(); pool = np.argsort(-s)[:int(pool_frac * len(s))]
    dn = (f.date - f.date.min()).dt.days.values
    p = pd.DataFrame({"i": pool, "sub": f.subscriber_id.values[pool], "dn": dn[pool]}).sort_values(["sub", "dn"])
    last = {}
    for i, sub, d in zip(p.i.values, p["sub"].values, p.dn.values):
        if sub in last and d - last[sub] < window: s[i] = -1.0
        else: last[sub] = d
    return s

def queue_metrics(f, score, frac=0.01, dedupe=True):
    """precision of the top `frac` of the alert queue + share of true incidents reached."""
    s = dedupe_scores(f, score) if dedupe else np.asarray(score)
    k = int(frac * len(s)); top = np.argsort(-s)[:k]
    y = f.label.values; hit = y[top] == 1
    inc = np.unique(f.incident.values[top][hit]); total = f.incident[f.label == 1].nunique()
    return float(hit.mean()), len(inc) / total, int(hit.sum())

def recent_alert_subs(db_path, day, window=7):
    """Subscribers already alerted in the previous `window` days (for incident de-duplication in the batch job)."""
    import os
    if not os.path.exists(db_path): return set()
    con = sqlite3.connect(db_path)
    try:
        q = pd.read_sql("select subscriber_id, date from review_queue", con)
    except Exception:
        return set()
    finally:
        con.close()
    q["date"] = pd.to_datetime(q.date); day = pd.Timestamp(day)
    return set(q[(q.date >= day - pd.Timedelta(days=window)) & (q.date < day)].subscriber_id)

# ---------------------------------------------------------- thresholds
def pick_alert_rate(band_precision, band_edges, breakeven, cap):
    """Largest cumulative alert rate whose marginal band precision >= breakeven, capped by reviewer capacity."""
    chosen = band_edges[0][0]
    for (lo, hi), p in zip(band_edges, band_precision):
        if p >= breakeven and hi <= cap: chosen = hi
        else: break
    return chosen

def retune(feedback, current_thr, min_precision=0.30, window=0.25):
    """Weekly re-tune: look at the lowest-scoring quarter of last week's reviewed alerts.
    If their precision fell below target raise the threshold to cut them; if every alert was true, relax slightly."""
    fb = feedback.sort_values("score", ascending=False).reset_index(drop=True)
    k = max(10, int(len(fb) * window)); tail = fb.tail(k)
    p = tail.is_true.mean()
    if p < min_precision:
        return float(tail.score.max()), p, "raised"
    if p > 0.8:
        return float(current_thr * 0.98), p, "relaxed"
    return float(current_thr), p, "kept"

# ----------------------------------------------------------- batch scoring
def train_bundle(train_df, models=("iforest", "ae"), alert_rate=0.02, seed=0):
    """alert_rate = total share of records the reviewers will see (rule hits + model hits)."""
    f = build_features(train_df)
    sc = fit_scaler(f[FEATURES]); Z = scale(f, sc)
    M = fit_models(Z, seed=seed, names=models)
    raw = raw_scores(M, Z)
    ref = {k: np.sort(v) for k, v in raw.items()}
    ens = np.mean([pct_rank(ref[k], raw[k]) for k in M], axis=0)
    rf, _ = dq_rules(f)
    ml_rate = max(alert_rate - rf.mean(), 0.003) / (1 - rf.mean())   # share of non-rule rows the model may flag
    thr = float(np.quantile(ens[~rf], 1 - ml_rate))
    return {"scaler": sc, "models": M, "ref": ref, "threshold": thr, "alert_rate": alert_rate,
            "ml_rate": float(ml_rate), "model_names": list(M)}

def score_day(history, today, bundle, recent=None):
    """history: >=14 previous days; today: the day to score. Returns review rows."""
    both = pd.concat([history, today], ignore_index=True)
    f = build_features(both)
    day = today.date.max()
    mask = (f.date == day).values
    fd = f[mask].reset_index(drop=True)
    Z = scale(fd, bundle["scaler"])
    raw = raw_scores(bundle["models"], Z)
    ens = np.mean([pct_rank(bundle["ref"][k], raw[k]) for k in bundle["model_names"]], axis=0)
    rf, rt = dq_rules(fd)
    flag = rf | (ens >= bundle["threshold"])
    if recent:                                   # same subscriber already alerted this week -> one alert per incident
        flag &= ~fd.subscriber_id.isin(recent).values
    idx = np.where(flag)[0]
    codes, texts = explain(fd, Z, idx, rf, rt)
    out = fd.iloc[idx][["date", "subscriber_id", "tower_id", "plan", "area"]].copy()
    out["score"] = np.where(rf[idx], 1.0, ens[idx]).round(4)
    out["priority"] = np.where(out.score >= 0.998, "High", np.where(out.score >= 0.99, "Medium", "Low"))
    out["reason_code"] = codes; out["reason_text"] = texts
    out["truth_label"] = fd.iloc[idx]["label"].values if "label" in fd else np.nan
    out["anomaly_type"] = fd.iloc[idx]["anomaly_type"].values if "anomaly_type" in fd else ""
    out["incident"] = fd.iloc[idx]["incident"].values if "incident" in fd else -1
    out["review_status"] = "pending"; out["reviewer_label"] = None
    out["date"] = out.date.dt.strftime("%Y-%m-%d")
    return out.sort_values("score", ascending=False).reset_index(drop=True)

def write_review_table(rows, db_path):
    con = sqlite3.connect(db_path)
    cols = [c for c in rows.columns if c not in ("truth_label", "anomaly_type", "incident")]
    rows[cols].to_sql("review_queue", con, if_exists="append", index=False)
    con.close()
