import hashlib, io, json, os, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.parse import quote

import altair as alt
import folium
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image
from scipy import stats
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from streamlit_folium import st_folium

st.set_page_config(page_title="Maharashtra Landslide Early Warning", page_icon="⛰️", layout="wide")

CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)
MODEL_FILE = Path("models.joblib")
GLC_URL = "https://raw.githubusercontent.com/frm1789/landslide-ea/master/global_landslide_catalog_export.csv"
MH_URL = "https://raw.githubusercontent.com/udit-001/india-maps-data/main/geojson/states/maharashtra.geojson"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
GEOCODE = "https://geocoding-api.open-meteo.com/v1/search"
TILE = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/11/{x}/{y}.png"
TZ = "Asia/Kolkata"
TRAIN_UNTIL = pd.Timestamp("2020-12-31")   # test split only; the final models use every year

LEVELS = ["Green", "Yellow", "Orange", "Red"]
COLORS = {"Green": "#2e9e44", "Yellow": "#e6b800", "Orange": "#f07c00", "Red": "#d62020"}
ACTIONS = {"Green": "No action needed. Keep watching the weather.",
           "Yellow": "Be alert. Look for cracks, bulging ground or muddy water on slopes. Clear drains.",
           "Orange": "Be ready to move. Avoid ghat roads. Keep an emergency kit ready. Officials: alert village staff.",
           "Red": "Move people living below steep slopes to safe shelter now. Close ghat roads. Inform taluka control room."}
SUSC = ["low", "moderate", "high"]
# events after the NASA catalogue (news reports); accuracy "1 km" = village located, "10 km" = taluka level
RECENT = [
    ("2005-07-26", 18.10, 73.45, "Jui, Mahad, Raigad", "10 km"),
    ("2005-07-26", 18.12, 73.36, "Dasgaon, Mahad, Raigad", "10 km"),
    ("2021-07-18", 19.05, 72.905, "Chembur (Bharat Nagar), Mumbai", "1 km"),
    ("2021-07-18", 19.105, 72.935, "Vikhroli, Mumbai", "1 km"),
    ("2021-07-22", 18.17, 73.55, "Taliye, Mahad, Raigad", "10 km"),
    ("2021-07-22", 17.95, 73.50, "Sakhar Sutarwadi, Poladpur, Raigad", "10 km"),
    ("2021-07-22", 17.97, 73.47, "Kevnale, Poladpur, Raigad", "10 km"),
    ("2021-07-22", 17.40, 73.75, "Mirgaon, Patan, Satara", "10 km"),
    ("2021-07-22", 17.43, 73.80, "Ambeghar, Patan, Satara", "10 km"),
    ("2021-07-22", 17.38, 73.78, "Humbarli, Patan, Satara", "10 km"),
    ("2021-07-22", 17.33, 73.83, "Dhokavle, Patan, Satara", "10 km"),
    ("2021-07-22", 17.98, 73.73, "Kondavli, Wai, Satara", "10 km"),
    ("2021-07-22", 17.99, 73.75, "Mojezor, Wai, Satara", "10 km"),
    ("2021-07-22", 17.78, 73.43, "Posare, Khed, Ratnagiri", "10 km"),
    ("2021-07-24", 18.235, 73.445, "Hirkaniwadi (Raigad fort), Mahad", "1 km"),
    ("2023-07-19", 18.93, 73.225, "Irshalwadi, Khalapur, Raigad", "1 km"),
    ("2025-06-23", 19.161, 73.688, "Pasarwadi (Malin), Ambegaon, Pune", "1 km"),
]
EXAMPLES = {"Irshalwadi - 19 Jul 2023": (18.93, 73.225, "2023-07-19"),
            "Taliye - 22 Jul 2021": (18.17, 73.55, "2021-07-22"),
            "Mirgaon, Satara - 22 Jul 2021": (17.40, 73.75, "2021-07-22"),
            "Malin - 30 Jul 2014": (19.161, 73.688, "2014-07-30")}
RAIN_F = ["r1", "r2", "r3", "r5", "r7", "r15", "r30", "api"]
TERR_F = ["elevation", "slope_centre", "slope_mean", "slope_max", "relief", "tpi", "roughness"]


# ============================================================== downloading (cached on disk)
_used = []


def throttle(w, limit=500):
    """Open-Meteo free tier: 600 calls a minute; a request longer than 2 weeks counts as several."""
    while True:
        now = time.time()
        _used[:] = [(t, x) for t, x in _used if now - t < 60]
        if sum(x for _, x in _used) + w <= limit or not _used:
            _used.append((now, w))
            return
        time.sleep(max(0.5, 60 - (now - _used[0][0])))


def fetch(url, params=None, max_age=None, raw=False, weight=1.0):
    key = hashlib.md5((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    f = CACHE / key
    if f.exists() and (max_age is None or time.time() - f.stat().st_mtime < max_age):
        b = f.read_bytes()
        return b if raw else json.loads(b)
    if "open-meteo" in url:
        throttle(weight)
    for i in range(6):
        try:
            r = requests.get(url, params=params, timeout=60)
        except requests.RequestException:
            time.sleep(3)
            continue
        if r.status_code == 429:
            if "daily" in r.text.lower():
                break
            time.sleep(20 * (i + 1))
            continue
        if r.status_code >= 500:
            time.sleep(5)
            continue
        if r.status_code != 200:
            raise RuntimeError(r.text[:200])
        f.write_bytes(r.content)
        return r.content if raw else r.json()
    if f.exists():
        b = f.read_bytes()
        return b if raw else json.loads(b)
    raise RuntimeError(f"Could not download data from {url.split('/')[2]}. Check internet / try later.")


def rain_archive(lat, lon, start, end):
    lat, lon = round(float(lat), 2), round(float(lon), 2)
    last_ok = pd.Timestamp(date.today()) - pd.Timedelta(days=6)
    start, end = pd.Timestamp(start), min(pd.Timestamp(end), last_ok)
    parts, y = [], start.year
    while y <= end.year:
        a, b = max(start, pd.Timestamp(y, 1, 1)), min(end, pd.Timestamp(y + 5, 12, 31))
        js = fetch(ARCHIVE, dict(latitude=lat, longitude=lon, start_date=f"{a:%Y-%m-%d}", end_date=f"{b:%Y-%m-%d}",
                                 daily="precipitation_sum", timezone=TZ),
                   max_age=None if b < last_ok else 86400, weight=((b - a).days + 1) / 14)
        parts.append(pd.Series(js["daily"]["precipitation_sum"], index=pd.to_datetime(js["daily"]["time"]), dtype=float))
        y += 6
    s = pd.concat(parts)
    return s[~s.index.duplicated()].fillna(0).rename("rain_mm")


def rain_forecast(lat, lon):
    js = fetch(FORECAST, dict(latitude=round(lat, 2), longitude=round(lon, 2), past_days=92, forecast_days=16,
                              daily="precipitation_sum,precipitation_probability_max", timezone=TZ),
               max_age=3 * 3600, weight=8)
    d = js["daily"]
    return pd.DataFrame({"rain_mm": pd.to_numeric(pd.Series(d["precipitation_sum"]), errors="coerce").values,
                         "chance": pd.to_numeric(pd.Series(d["precipitation_probability_max"]), errors="coerce").values},
                        index=pd.to_datetime(d["time"]))


def rain_now(lat, lon):
    fc = rain_forecast(lat, lon)
    old = rain_archive(lat, lon, fc.index[0] - pd.Timedelta(days=40), fc.index[0] - pd.Timedelta(days=1)).to_frame()
    df = pd.concat([old, fc])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["rain_mm"] = df.rain_mm.fillna(0)
    return df


def search_place(name):
    js = fetch(GEOCODE, dict(name=name, count=20, language="en", format="json", countryCode="IN"), max_age=30 * 86400)
    return [r for r in js.get("results", []) if "Maharashtra" in (r.get("admin1") or "")]


def _tile(xy):
    arr = np.asarray(Image.open(io.BytesIO(fetch(TILE.format(x=xy[0], y=xy[1]), raw=True))).convert("RGB"), float)
    return arr[..., 0] * 256 + arr[..., 1] + arr[..., 2] / 256 - 32768


def elevation(lats, lons):
    """AWS Terrain Tiles, zoom 11 (~70 m pixels)."""
    px = (np.asarray(lons) + 180) / 360 * 2048 * 256
    py = (1 - np.arcsinh(np.tan(np.radians(np.asarray(lats)))) / np.pi) / 2 * 2048 * 256
    tx, ty = (px // 256).astype(int), (py // 256).astype(int)
    keys = sorted(set(zip(tx.tolist(), ty.tolist())))
    with ThreadPoolExecutor(8) as ex:
        tiles = dict(zip(keys, ex.map(_tile, keys)))
    ix, iy = (px % 256).astype(int), (py % 256).astype(int)
    return np.array([tiles[(a, b)][j, i] for a, b, i, j in zip(tx, ty, ix, iy)])


# ============================================================== data
@st.cache_data
def districts():
    gj = json.loads(fetch(MH_URL, raw=True))
    feats = [{"type": "Feature", "properties": {"district": f["properties"]["district"]},
              "geometry": shape(f["geometry"]).simplify(0.01).__geo_interface__} for f in gj["features"]]
    return {"type": "FeatureCollection", "features": feats}


@st.cache_resource
def state_shape():
    return unary_union([shape(f["geometry"]) for f in districts()["features"]])


def in_mh(lat, lon):
    return state_shape().contains(Point(lon, lat))


def district_of(lat, lon):
    for f in districts()["features"]:
        if shape(f["geometry"]).contains(Point(lon, lat)):
            return f["properties"]["district"]
    return "-"


@st.cache_data
def landslides():
    d = pd.read_csv(io.BytesIO(fetch(GLC_URL, raw=True)))
    d["date"] = pd.to_datetime(d.event_date, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    d = d[d.latitude.between(15.5, 22.2) & d.longitude.between(72.5, 81) & ~d.landslide_trigger.isin(["construction", "mining"])]
    area = state_shape().buffer(0.05)
    d = d[[area.contains(Point(x, y)) for x, y in zip(d.longitude, d.latitude)]]
    out = pd.DataFrame(dict(date=d.date.dt.normalize(), lat=d.latitude, lon=d.longitude,
                            place=d.location_description.str.slice(0, 70), accuracy=d.location_accuracy.fillna("unknown"),
                            source="NASA Global Landslide Catalog"))
    rec = pd.DataFrame(RECENT, columns=["date", "lat", "lon", "place", "accuracy"])
    rec["date"], rec["source"] = pd.to_datetime(rec.date), "news reports"
    return pd.concat([out, rec]).dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


# ============================================================== features
def rain_features(rain):
    f = pd.DataFrame(index=rain.index)
    for n in (1, 2, 3, 5, 7, 15, 30):
        f[f"r{n}"] = rain.rolling(n, min_periods=1).sum()
    a, api = 0.0, []
    for v in rain.values:
        a = 0.9 * a + v
        api.append(a)
    f["api"] = api
    # running rain event (E, D): ends after 2 days below 5 mm
    E, D, on, e, n, dry = [], [], False, 0.0, 0, 0
    for r in rain.values:
        if r > 5:
            if not on:
                on, e, n, dry = True, 0.0, 0, 0
            e, n, dry = e + r, n + 1 + dry, 0
        elif on:
            e, dry = e + r, dry + 1
            if dry >= 2:
                on, e, n = False, 0.0, 0
        E.append(e if on else 0.0)
        D.append(n if on else 0)
    f["E"], f["D"] = E, D
    return f


def logx(f):
    return np.log1p(f[RAIN_F].clip(lower=0).values)


def terrain(lats, lons):
    """7x7 elevation points ~300 m apart around each place -> slope, relief, roughness."""
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    off = (np.arange(7) - 3) * 0.0027
    glat = lats[:, None, None] + off[::-1][None, :, None] + 0 * off[None, None, :]
    glon = lons[:, None, None] + off[None, None, :] + 0 * off[None, :, None]
    z = elevation(glat.ravel(), glon.ravel()).reshape(len(lats), 7, 7)
    rows = []
    for k in range(len(lats)):
        gy, gx = np.gradient(z[k], 0.0027 * 111320, 0.0027 * 111320 * np.cos(np.radians(lats[k])))
        s = np.degrees(np.arctan(np.hypot(gx, gy)))
        rows.append(dict(elevation=z[k, 3, 3], slope_centre=s[2:5, 2:5].mean(), slope_mean=s.mean(),
                         slope_max=s.max(), relief=np.ptp(z[k]), tpi=z[k, 3, 3] - z[k].mean(), roughness=z[k].std()))
    return pd.DataFrame(rows)


# ============================================================== training (first run only)
def fit_rain(t):
    """Logistic model on rain features. Cut-offs are set so few normal monsoon days get flagged."""
    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    p_cv = np.zeros(len(t))
    for yr in t.year.unique():
        m = (t.year == yr).values
        if t.label[~m].sum():
            p_cv[m] = make().fit(logx(t[~m]), t.label[~m]).predict_proba(logx(t[m]))[:, 1]
    model = make().fit(logx(t), t.label)
    pos = p_cv[t.label.values == 1]
    neg = p_cv[(t.label.values == 0) & t.index.month.isin([6, 7, 8, 9])]
    cut = [float(np.quantile(neg, q)) for q in (0.85, 0.95, 0.99)]      # 15 % / 5 % / 1 % of monsoon days
    lab = t.label.values
    metrics = {}
    for l, c in zip(LEVELS[1:], cut):                                  # warning at this level or higher
        pred = p_cv >= c
        tp, fp = int((pred & (lab == 1)).sum()), int((pred & (lab == 0)).sum())
        fn, tn = int((~pred & (lab == 1)).sum()), int((~pred & (lab == 0)).sum())
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        metrics[l] = dict(accuracy=(tp + tn) / len(lab) * 100, precision=prec * 100, recall=rec * 100,
                          f1=(2 * prec * rec / (prec + rec) * 100) if prec + rec else 0.0, tp=tp, fp=fp, fn=fn, tn=tn)
    return model, cut, dict(cv_auc=float(roc_auc_score(t.label, p_cv)), metrics=metrics,
                            caught={l: float((pos >= c).mean() * 100) for l, c in zip(LEVELS[1:], cut)},
                            flagged={l: float((neg >= c).mean() * 100) for l, c in zip(LEVELS[1:], cut)})


def fit_susc(X, y):
    cands = {"Random Forest": lambda: RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0),
             "Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))}
    aucs = {}
    for name, mk in cands.items():
        p = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            p[b] = mk().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        aucs[name] = float(roc_auc_score(y, p))
    best = max(aucs, key=aucs.get)
    model = cands[best]().fit(X, y)
    p_rnd = model.predict_proba(X[y == 0])[:, 1]
    return model, [float(np.quantile(p_rnd, 0.6)), float(np.quantile(p_rnd, 0.85))], best, aucs


def train(log, bar):
    ev = landslides()
    log(f"{len(ev)} dated landslides in Maharashtra, {ev.date.min():%Y} to {ev.date.max():%Y}")

    # rainfall around every landslide: that day is a positive, other days of that season are negatives
    ev["cell"] = list(zip((ev.lat / 0.25).round() * 0.25, (ev.lon / 0.25).round() * 0.25))
    groups = list(ev.groupby(["cell", ev.date.dt.year]))
    rows = []
    for i, ((cell, yr), g) in enumerate(groups):
        bar.progress((i + 1) / len(groups), text=f"Rainfall around past landslides {i + 1}/{len(groups)}")
        f = rain_features(rain_archive(cell[0], cell[1], f"{yr}-03-01", f"{yr}-11-30"))
        f = f[f.index >= f"{yr}-04-01"].copy()
        f["label"], f["year"] = 0, yr
        for d in g.date:
            f.loc[(f.index >= d - pd.Timedelta(days=2)) & (f.index <= d + pd.Timedelta(days=2)), "label"] = -1
            if d in f.index:
                f.loc[d, "label"] = 1
        rows.append(f)
    t = pd.concat(rows)
    t = t[t.label >= 0]

    # terrain for well-located landslides and 400 random places
    bar.progress(0.0, text="Terrain for landslide and random places ...")
    rng = np.random.default_rng(1)
    rnd = []
    while len(rnd) < 400:
        la, lo = rng.uniform(15.6, 22.05), rng.uniform(72.65, 80.9)
        if in_mh(la, lo):
            rnd.append((la, lo))
    rnd = np.array(rnd)
    good = ev[~ev.accuracy.isin(["10 km", "10km", "25km", "50km", "unknown"])]
    X = terrain(np.r_[good.lat, rnd[:, 0]], np.r_[good.lon, rnd[:, 1]])[TERR_F].values
    y = np.r_[np.ones(len(good)), np.zeros(len(rnd))]
    old = np.r_[(good.date <= TRAIN_UNTIL).values, np.ones(len(rnd), bool)]

    # 1) honest test: models that only saw landslides up to 2020, checked on 2021-2025
    tr, te = t[t.index <= TRAIN_UNTIL], t[t.index > TRAIN_UNTIL]
    rm, rc, rinfo = fit_rain(tr)
    sm, sc, _, _ = fit_susc(X[old], y[old])
    M_test = dict(rain_model=rm, rain_cut=rc, susc_model=sm, susc_cut=sc, info=dict(ed=(1, 1)))
    test_auc = float(roc_auc_score(te.label, rm.predict_proba(logx(te))[:, 1])) if te.label.sum() else None
    bt = []
    for e in ev[ev.date > TRAIN_UNTIL].itertuples():
        df, _ = replay(M_test, e.lat, e.lon, e.date, before=5, after=0)
        lv = lambda k: LEVELS[int(df.level_idx.get(e.date - pd.Timedelta(days=k), 0))]
        bt.append({"date": f"{e.date:%d %b %Y}", "place": e.place, "3 days before": lv(3), "2 days before": lv(2),
                   "1 day before": lv(1), "on the day": lv(0), "3-day rain (mm)": round(df.r3.get(e.date, np.nan))})
    log(f"Test on 2021-2025 landslides (model trained up to 2020): AUC {test_auc:.2f}")

    # 2) final models used by the app: trained on ALL landslides 2005-2025
    rain_model, rain_cut, info = fit_rain(t)
    susc_model, susc_cut, best, aucs = fit_susc(X, y)
    evd = t[t.label == 1]
    lx, ly = np.log10(evd.D.clip(lower=1)), np.log10(evd.E.clip(lower=1))
    g, b = np.polyfit(lx, ly, 1)
    mu, sd = stats.norm.fit(ly - (g * lx + b))
    info.update(n_train=int(t.label.sum()), n_days=len(t), test_auc=test_auc, test_cv_auc=rinfo["cv_auc"],
                susc=(best, aucs), ed=(10 ** (b + stats.norm.ppf(0.05, mu, sd)), g),
                years=f"{ev.date.min():%Y}-{ev.date.max():%Y}")
    log(f"Final rain model on all years: AUC {info['cv_auc']:.2f} (leave-one-year-out). "
        f"Susceptibility: {best}, AUC {aucs[best]:.2f}")
    M = dict(rain_model=rain_model, rain_cut=rain_cut, susc_model=susc_model, susc_cut=susc_cut, info=info,
             backtest=pd.DataFrame(bt), version=4)
    joblib.dump(M, MODEL_FILE)
    return M


# ============================================================== risk
def assess(M, lat, lon, rain, movement=False):
    s = terrain([lat], [lon]).iloc[0]
    s["p"] = M["susc_model"].predict_proba(s[TERR_F].values[None, :].astype(float))[0, 1]
    s["level"] = int(np.digitize(s.p, M["susc_cut"]))
    f = rain_features(rain.rain_mm)
    df = rain.join(f)
    df["p_trigger"] = M["rain_model"].predict_proba(logx(f))[:, 1]
    df["rain_level"] = np.digitize(df.p_trigger, M["rain_cut"])
    a5, g = M["info"]["ed"]
    df["ed_ratio"] = df.E / (a5 * df.D.clip(lower=1) ** g)
    df["level_idx"] = np.clip(df.rain_level + s.level - 1 + int(movement) - 1, 0, 3)
    df["level"] = df.level_idx.map(dict(enumerate(LEVELS)))
    return df, s


def replay(M, lat, lon, day, movement=False, before=45, after=10):
    day = pd.Timestamp(day)
    rain = rain_archive(lat, lon, day - pd.Timedelta(days=before + 40), day + pd.Timedelta(days=after)).to_frame()
    rain["chance"] = np.nan
    df, s = assess(M, lat, lon, rain, movement)
    return df[df.index >= day - pd.Timedelta(days=before)], s


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def get_risk(_M, lat, lon, movement, replay_day):
    if replay_day:
        return replay(_M, lat, lon, replay_day, movement)
    return assess(_M, lat, lon, rain_now(lat, lon), movement)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_rain_ml(lat, lon, recent):
    return rain_ml(lat, lon, recent)


def reasons(row, s):
    out = [f"{row.r3:.0f} mm rain in 3 days, {row.r15:.0f} mm in 15 days",
           f"rain trigger chance {row.p_trigger * 100:.0f}% (learned from past Maharashtra landslides)"]
    if row.ed_ratio >= 1:
        out.append(f"rain is {row.ed_ratio:.1f}x the landslide rainfall threshold")
    out.append(f"{SUSC[int(s.level)]} slope susceptibility (slope {s.slope_mean:.0f}°, relief {s.relief:.0f} m)")
    return out


def rain_ml(lat, lon, recent):
    """Next-7-day rain from past data at this place (gradient boosting vs 'normal' climatology)."""
    hist = rain_archive(lat, lon, "2010-01-01", date.today())
    full = pd.concat([hist, recent.loc[recent.index <= pd.Timestamp(date.today()), "rain_mm"]])
    full = full[~full.index.duplicated(keep="first")].sort_index()
    nxt = full[::-1].rolling(7, min_periods=7).sum()[::-1].shift(-1)
    split = pd.Timestamp("2022-01-01")
    clim = nxt[nxt.index < split].groupby(nxt.index[nxt.index < split].dayofyear).mean()
    clim = clim.reindex(range(1, 367)).interpolate().bfill().rolling(15, center=True, min_periods=1).mean()
    X = pd.DataFrame(index=full.index)
    X["sin"], X["cos"] = np.sin(2 * np.pi * full.index.dayofyear / 365.25), np.cos(2 * np.pi * full.index.dayofyear / 365.25)
    for n in (1, 3, 7, 15, 30):
        X[f"r{n}"] = full.rolling(n, min_periods=1).sum()
    X["normal"] = clim.reindex(full.index.dayofyear).values
    ok = nxt.notna()
    tr, te = ok & (X.index < split), ok & (X.index >= split)
    reg = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, random_state=0).fit(X[tr], nxt[tr])
    pred = reg.predict(X[te])
    skill = dict(mae=mean_absolute_error(nxt[te], pred), mae_normal=mean_absolute_error(nxt[te], X.normal[te]))
    curve = pd.DataFrame({"actual": nxt[te], "model": pred, "normal": X.normal[te]})
    reg.fit(X[ok], nxt[ok])
    nxt7 = float(reg.predict(X.iloc[[-1]])[0])
    monthly = full.groupby([full.index.year, full.index.month]).sum().unstack()
    return nxt7, float(X.normal.iloc[-1]), skill, curve, monthly


# ============================================================== look and feel
CSS = """
<style>
@keyframes fadeUp {from {opacity: 0; transform: translateY(14px);} to {opacity: 1; transform: none;}}
@keyframes pulse {0%, 100% {box-shadow: 0 0 0 0 rgba(214, 32, 32, .45);} 50% {box-shadow: 0 0 0 14px rgba(214, 32, 32, 0);}}
.stApp {background: linear-gradient(180deg, #e0f2fe 0%, #bae6fd 45%, #e0f2fe 100%); background-attachment: fixed;}
[data-testid="stHeader"] {background: transparent;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp td, .stApp th {color: #1e3a8a;}
.main h1, .main h2, .main h3, .main h4, [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 {color: #6d28d9 !important;}
.stApp b, .stApp strong {color: #5b21b6;}
[data-testid="stMetricLabel"] p {color: #7c3aed !important; font-weight: 600;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {color: #1e3a8a !important; font-size: 1.7rem !important;
    white-space: nowrap !important; overflow: visible !important; text-overflow: clip !important;}
[data-testid="stCaptionContainer"] p {color: #3b4a8f !important;}
.stTabs button[data-baseweb="tab"] p {color: #1e3a8a; font-weight: 600;}
.stTabs button[aria-selected="true"] p {color: #7c3aed !important;}

section[data-testid="stSidebar"] {background: linear-gradient(180deg, #2e2a4f 0%, #3b3561 60%, #2a2547 100%) !important;
    border-right: 1px solid rgba(167, 139, 250, .25);}
section[data-testid="stSidebar"] *:not(svg):not(path) {color: #ede9fe !important;}
section[data-testid="stSidebar"] h2 {color: #ffffff !important;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color: #c4b5fd !important;}
section[data-testid="stSidebar"] [data-baseweb="select"] > div, section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="base-input"], section[data-testid="stSidebar"] div:has(> input),
section[data-testid="stSidebar"] input {background-color: #f5f3ff !important; border-color: #a78bfa !important;}
section[data-testid="stSidebar"] [data-testid="stDateInputField"] {background-color: #f5f3ff !important;
    border: 1px solid #a78bfa !important; border-radius: 8px;}
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] div:has(> input) *, section[data-testid="stSidebar"] [data-testid="stDateInputField"] *,
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button * {
    color: #1e3a8a !important; -webkit-text-fill-color: #1e3a8a !important;}
section[data-testid="stSidebar"] [data-baseweb="select"] svg, section[data-testid="stSidebar"] div:has(> input) svg,
section[data-testid="stSidebar"] [data-testid="stDateInputField"] svg {color: #1e3a8a !important;}
section[data-testid="stSidebar"] input::placeholder {color: #6b6fa8 !important; -webkit-text-fill-color: #6b6fa8 !important;}
section[data-testid="stSidebar"] .stButton button {background: #7c3aed !important; border: none !important;}
section[data-testid="stSidebar"] .stButton button:hover {background: #8b5cf6 !important;}
section[data-testid="stSidebar"] hr {border-color: rgba(237, 233, 254, .2) !important;}
section[data-testid="stSidebar"] svg {fill: #ede9fe; color: #ede9fe;}
.block-container {padding-top: 2rem; animation: fadeUp .6s ease both;}
.hero {background: linear-gradient(120deg, #1e3a8a 0%, #6d28d9 55%, #38bdf8 100%); color: #fff; border-radius: 22px;
    padding: 26px 32px; box-shadow: 0 12px 30px rgba(3, 105, 161, .28); margin-bottom: 18px; animation: fadeUp .5s ease both;}
.hero h1, .hero h1 *, .hero p {color: #fff !important;}
.hero h1 {font-size: 2.1rem; margin: 0; padding: 0;}
.hero p {margin: 6px 0 0; opacity: .92; font-size: 1.02rem; color: #fff !important;}
.level, .level div, .level * {color: #fff !important;}
.card {background: rgba(255, 255, 255, .82); border-radius: 18px; padding: 18px 22px; margin-bottom: 14px;
    box-shadow: 0 6px 18px rgba(14, 116, 144, .12); animation: fadeUp .55s ease both;}
.level {border-radius: 20px; padding: 24px 26px; color: #fff; box-shadow: 0 10px 26px rgba(0, 0, 0, .15);
    transition: transform .3s ease; animation: fadeUp .5s ease both;}
.level:hover {transform: scale(1.015);}
.level.Red {animation: fadeUp .5s ease both, pulse 2s ease-in-out infinite;}
.level .big {font-size: 46px; font-weight: 800; line-height: 1.1; margin: 4px 0;}
[data-testid="stMetric"] {background: rgba(255, 255, 255, .8); border-radius: 16px; padding: 12px 16px;
    box-shadow: 0 4px 14px rgba(14, 116, 144, .12); transition: transform .25s ease, box-shadow .25s ease;}
[data-testid="stMetric"]:hover {transform: translateY(-3px); box-shadow: 0 10px 24px rgba(14, 116, 144, .22);}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs button[data-baseweb="tab"] {border-radius: 10px; padding: 6px 16px !important; background: rgba(255, 255, 255, .6);
    transition: background .25s ease, color .25s ease;}
.stTabs button[data-baseweb="tab"]:hover {background: rgba(255, 255, 255, .95);}
.stTabs button[aria-selected="true"] {background: #ede9fe !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}
.stButton button, .stLinkButton a {border-radius: 12px; transition: transform .2s ease, box-shadow .2s ease;}
.stButton button:hover, .stLinkButton a:hover {transform: translateY(-2px); box-shadow: 0 8px 18px rgba(2, 132, 199, .3);}
[data-testid="stDataFrame"], [data-testid="stVegaLiteChart"], iframe {border-radius: 14px; overflow: hidden;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def chart_style(c):
    return c.properties(background="transparent").configure_view(strokeWidth=0).configure_axis(
        gridColor="#cfe8f7", labelColor="#1e3a8a", titleColor="#6d28d9").configure_title(color="#6d28d9", dx=6).configure_legend(
        labelColor="#1e3a8a", titleColor="#6d28d9")



st.markdown("""
<style>
.msg {background: #ffffff; border-left: 6px solid var(--c, #f07c00); border-radius: 14px; padding: 14px 18px;
    white-space: pre-wrap; word-wrap: break-word; line-height: 1.55; color: #1e3a8a; margin: 6px 0 8px;
    box-shadow: 0 4px 14px rgba(14, 116, 144, .12); animation: fadeUp .45s ease both;}
.msg .note {display: block; font-size: .8rem; color: #7c3aed; margin-bottom: 4px; font-weight: 600;}
.login-card {max-width: 460px; margin: 4vh auto 0; background: rgba(255, 255, 255, .85); border-radius: 24px;
    padding: 30px 34px 10px; box-shadow: 0 20px 50px rgba(30, 58, 138, .18); animation: fadeUp .6s ease both;}
.login-card h1 {color: #6d28d9 !important; font-size: 1.8rem; margin: 0;}
.pill {display: inline-block; padding: 3px 12px; border-radius: 999px; color: #fff !important; font-weight: 700;
    font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

USERS_FILE = Path("users.json")
HEAVY_MM = 64.5              # IMD "heavy rain" day
WATCH = [                    # places checked automatically for warnings: (name, lat, lon)
    ("Irshalwadi, Khalapur", 18.93, 73.225), ("Taliye, Mahad", 18.17, 73.55), ("Mahad town", 18.08, 73.42),
    ("Poladpur", 17.98, 73.47), ("Malin, Ambegaon", 19.161, 73.688), ("Malshej Ghat", 19.33, 73.78),
    ("Kasara Ghat", 19.63, 73.48), ("Lonavala - Khandala", 18.75, 73.41), ("Matheran", 18.98, 73.27),
    ("Mahabaleshwar", 17.92, 73.66), ("Patan - Koyna", 17.40, 73.75), ("Khed, Ratnagiri", 17.72, 73.40),
    ("Chiplun", 17.53, 73.52), ("Amba Ghat", 16.98, 73.80), ("Mumbai - Chembur hills", 19.05, 72.905),
]


# ============================================================== login
def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100_000).hex()


def load_users():
    try:
        return json.loads(USERS_FILE.read_text())
    except Exception:
        return {}


def check_login(user, password):
    try:                                           # accounts added in Streamlit secrets: [users] name = "password"
        if user in st.secrets.get("users", {}) and st.secrets["users"][user] == password:
            return True
    except Exception:
        pass
    u = load_users().get(user)
    return bool(u) and _hash(password, u["salt"]) == u["hash"]


def login_page():
    st.markdown("<style>section[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'] {display: none;}</style>",
                unsafe_allow_html=True)
    st.markdown("<div class='login-card'><h1>⛰️ Landslide Early Warning</h1>"
                "<p>Maharashtra · live rainfall, forecast and landslide risk</p></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        t_in, t_up = st.tabs(["Login", "Create account"])
        with t_in:
            with st.form("login"):
                user = st.text_input("Username").strip().lower()
                pw = st.text_input("Password", type="password")
                if st.form_submit_button("Login", type="primary", width="stretch"):
                    if check_login(user, pw):
                        st.session_state.user = user
                        st.rerun()
                    else:
                        st.error("Wrong username or password.")
        with t_up:
            with st.form("signup"):
                name = st.text_input("Full name")
                user = st.text_input("Choose a username").strip().lower()
                pw = st.text_input("Choose a password", type="password")
                pw2 = st.text_input("Repeat password", type="password")
                if st.form_submit_button("Create account", type="primary", width="stretch"):
                    users = load_users()
                    if not user or len(pw) < 6:
                        st.error("Username needed and password of at least 6 characters.")
                    elif pw != pw2:
                        st.error("Passwords do not match.")
                    elif user in users:
                        st.error("That username is taken.")
                    else:
                        salt = os.urandom(16).hex()
                        users[user] = dict(name=name, salt=salt, hash=_hash(pw, salt))
                        USERS_FILE.write_text(json.dumps(users))
                        st.session_state.user = user
                        st.rerun()


# ============================================================== shared helpers
def require_models():
    if not MODEL_FILE.exists():
        st.markdown("<div class='card'><b>First run.</b> The models are trained from real data: NASA landslide catalogue "
                    "and news reports (2005-2025), ERA5 rainfall and terrain. This takes about 5 minutes, once.</div>",
                    unsafe_allow_html=True)
        if st.button("Start training", type="primary"):
            bar = st.progress(0.0)
            with st.status("Training ...", expanded=True) as box:
                train(st.write, bar)
                st.cache_data.clear()
                box.update(label="Training finished", state="complete")
            st.rerun()
        st.stop()
    M = joblib.load(MODEL_FILE)
    if M.get("version") != 4:
        MODEL_FILE.unlink()
        st.rerun()
    return M


def worst_ahead(df, day, n=3):
    ahead = df[df.index >= day].head(n)
    return ahead.loc[ahead.level_idx.idxmax()]


def message_card(text, level, key, note=""):
    st.markdown(f"<div class='msg' style='--c:{COLORS[level]}'>"
                + (f"<span class='note'>{note}</span>" if note else "") + f"{text}</div>", unsafe_allow_html=True)
    pr = prefs() if "user" in st.session_state else {}
    phone = "".join(ch for ch in pr.get("phone", "") if ch.isdigit())
    a, b = st.columns(2)
    with a:
        st.link_button("📲 Send on WhatsApp", "https://wa.me/?text=" + quote(text), type="primary", key=key,
                       width="stretch")
    if phone:
        with b:
            st.link_button(f"📲 Send to {pr.get('contact') or phone}", f"https://wa.me/{phone}?text=" + quote(text),
                           key=key + "_c", width="stretch")


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def live_warnings(_M, day, places):
    rows = []
    for name, lat, lon in places:
        try:
            df, s = assess(_M, lat, lon, rain_now(lat, lon))
        except Exception:
            continue
        w = worst_ahead(df, pd.Timestamp(day))
        rows.append(dict(place=name, lat=lat, lon=lon, level=w.level, level_idx=int(w.level_idx), date=w.name,
                         rain_3d=float(w.r3), chance=float(w.p_trigger), facts=rain_facts(w, s)))
    return pd.DataFrame(rows)


def live_warnings_panel(M):
    mine = tuple((p["name"], p["lat"], p["lon"]) for p in prefs().get("places", []))
    places = mine + tuple(w for w in WATCH if w[0] not in {m[0] for m in mine})
    with st.spinner(f"Checking {len(places)} landslide-prone places for warnings ..."):
        lw = live_warnings(M, str(date.today()), places)
    if lw.empty:
        return
    hot = lw[lw.level_idx >= 2].sort_values(["level_idx", "chance"], ascending=False)
    if len(hot):
        st.markdown(f"<div class='threat' style='background:linear-gradient(120deg,{COLORS[hot.level.iloc[0]]},"
                    f"{COLORS[hot.level.iloc[0]]}bb)'><div class='t'>🚨 {len(hot)} automatic landslide warning(s) "
                    f"for the next 3 days</div>{', '.join(hot.place)}</div>", unsafe_allow_html=True)
        with st.expander("Open the warnings and send them on WhatsApp", expanded=True):
            for i, r in enumerate(hot.itertuples()):
                try:
                    safe = nearest_safe(safe_places(r.lat, r.lon))
                except Exception:
                    safe = {}
                message_card(build_warning(r.place, r.level, r.date, r.facts, safe), r.level, key=f"lw{i}",
                             note=f"Automatic warning · {r.level} · {lang()}")
    else:
        st.markdown(f"<div class='card'>✅ <b>No landslide threat</b> expected in the next 3 days at the {len(places)} watched "
                    "landslide-prone places. Warnings appear here automatically when the forecast changes.</div>",
                    unsafe_allow_html=True)
    with st.expander("Status of watched places"):
        t = lw[["place", "level", "date", "rain_3d", "chance"]].copy()
        t["place"] = [("⭐ " if p in {m[0] for m in mine} else "") + p for p in t.place]
        t["date"] = t.date.dt.strftime("%a %d %b")
        t["chance"] = (t.chance * 100).round(0)
        st.dataframe(t.rename(columns={"rain_3d": "3-day rain (mm)", "chance": "trigger chance (%)"}).round(0)
                     .style.map(lambda v: f"background-color:{COLORS[v]};color:white" if v in COLORS else "",
                                subset=["level"]), hide_index=True, width="stretch")


# ============================================================== 2027 outlook
OUTLOOK_YEARS = list(range(2016, 2026))


@st.cache_data(show_spinner=False)
def district_points():
    rng = np.random.default_rng(7)
    rows = []
    for f in districts()["features"]:
        g = shape(f["geometry"])
        c = g.representative_point()
        minx, miny, maxx, maxy = g.bounds
        sample = []
        while len(sample) < 6:
            x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
            if g.contains(Point(x, y)):
                sample.append((y, x))
        rows.append(dict(district=f["properties"]["district"], lat=round(c.y, 2), lon=round(c.x, 2), sample=sample))
    return pd.DataFrame(rows)


def outlook_2027(M, progress=None):
    """Learns from the last 10 monsoons in every district and projects 2027."""
    out_file = Path("outlook_2027.joblib")
    if out_file.exists():
        return joblib.load(out_file)
    pts = district_points()
    n = len(pts)
    # terrain: landslide-prone share of each district (6 sample points per district)
    flat = [p for s in pts["sample"] for p in s]
    terr = terrain([p[0] for p in flat], [p[1] for p in flat])
    prob = M["susc_model"].predict_proba(terr[TERR_F].values)[:, 1].reshape(n, 6)
    s_lvl = np.digitize(np.quantile(prob, 0.8, axis=1), M["susc_cut"])
    # rain: one request per year for all districts (May-Sep)
    series = {d: [] for d in pts.district}
    for k, yr in enumerate(OUTLOOK_YEARS):
        if progress:
            progress(k / len(OUTLOOK_YEARS), f"Downloading monsoon {yr} for {n} districts ...")
        js = fetch(ARCHIVE, dict(latitude=",".join(map(str, pts.lat)), longitude=",".join(map(str, pts.lon)),
                                 start_date=f"{yr}-05-01", end_date=f"{yr}-09-30", daily="precipitation_sum",
                                 timezone=TZ), weight=n * 153 / 14)
        js = js if isinstance(js, list) else [js]
        for d, j in zip(pts.district, js):
            series[d].append(pd.Series(j["daily"]["precipitation_sum"], index=pd.to_datetime(j["daily"]["time"]),
                                       dtype=float).fillna(0))
    hist = landslides()
    hist_d = pd.Series([district_of(a, b) for a, b in zip(hist.lat, hist.lon)]).value_counts()
    yearly, monthly, rows = [], [], []
    for (d, s_list), lvl in zip(series.items(), s_lvl):
        tot, heavy, threat = [], [], []
        for yr, r in zip(OUTLOOK_YEARS, s_list):
            feat = rain_features(r)
            level = np.clip(np.digitize(M["rain_model"].predict_proba(logx(feat))[:, 1], M["rain_cut"]) + lvl - 2, 0, 3)
            m = r.index.month >= 6
            tot.append(r[m].sum()); heavy.append(int((r[m] >= HEAVY_MM).sum())); threat.append(int((level[m] >= 2).sum()))
            yearly.append(dict(district=d, year=yr, rain=r[m].sum(), heavy_days=heavy[-1], threat_days=threat[-1]))
            for mo in (6, 7, 8, 9):
                mm = r.index.month == mo
                monthly.append(dict(district=d, year=yr, month=mo, heavy=bool((r[mm] >= HEAVY_MM).any()),
                                    threat=bool((level[mm] >= 2).any())))
        tot, heavy, threat = map(np.array, (tot, heavy, threat))
        yrs = np.array(OUTLOOK_YEARS)
        slope, icpt = np.polyfit(yrs, tot, 1)
        proj = max(slope * 2027 + icpt, 0)
        sd = max(np.std(tot - (slope * yrs + icpt), ddof=2), 1)
        mean = tot.mean()
        p_heavy = 1 - stats.norm.cdf(1.1 * mean, proj, sd)
        p_low = stats.norm.cdf(0.9 * mean, proj, sd)
        lam = threat.mean()
        rows.append(dict(district=d, expected_rain=proj, avg_rain=mean, trend_mm_per_year=slope,
                         p_heavy=p_heavy, p_low=p_low, p_normal=max(0, 1 - p_heavy - p_low),
                         heavy_days=max(np.polyval(np.polyfit(yrs, heavy, 1), 2027), 0),
                         landslide_chance=1 - np.exp(-lam), threat_days=lam,
                         susceptibility=SUSC[int(lvl)], past_landslides=int(hist_d.get(d, 0))))
    out = pd.DataFrame(rows)
    out["risk"] = pd.cut(out.landslide_chance, [-1, .2, .5, .8, 2], labels=["Low", "Moderate", "High", "Very high"])
    res = dict(table=out, yearly=pd.DataFrame(yearly), monthly=pd.DataFrame(monthly))
    joblib.dump(res, out_file)
    if progress:
        progress(1.0, "Done")
    return res


RISK_COLORS = {"Low": "#2e9e44", "Moderate": "#e6b800", "High": "#f07c00", "Very high": "#d62020"}


def prediction_page():
    st.markdown("<div class='hero'><h1>🔮 2027 Monsoon & Landslide Outlook</h1>"
                "<p>Chances of heavy or low rain and of landslide-threat days in every district of Maharashtra</p></div>",
                unsafe_allow_html=True)
    M = require_models()
    if not Path("outlook_2027.joblib").exists():
        st.markdown("<div class='card'>The outlook is built from the last 10 monsoons (2016-2025) in all 35 districts. "
                    "The first time it downloads the rainfall and takes about 7-8 minutes; after that it opens "
                    "instantly.</div>", unsafe_allow_html=True)
        if not st.button("Build the 2027 outlook", type="primary"):
            st.stop()
        bar = st.progress(0.0, "Starting ...")
        outlook_2027(M, progress=lambda f, t: bar.progress(min(f, 1.0), t))
        st.rerun()
    res = outlook_2027(M)
    tb, yearly, monthly = res["table"], res["yearly"], res["monthly"]

    top = tb.sort_values("landslide_chance", ascending=False)
    a, b, c, d = st.columns(4)
    a.metric("Districts at high / very high risk", int(tb.risk.isin(["High", "Very high"]).sum()))
    b.metric("Most at risk", top.district.iloc[0])
    c.metric("Wettest expected", tb.sort_values("expected_rain").district.iloc[-1])
    d.metric("Highest heavy-monsoon chance", tb.sort_values("p_heavy").district.iloc[-1])

    view = st.radio("Show on map", ["Landslide chance 2027", "Heavy monsoon chance", "Expected monsoon rain"],
                    horizontal=True)
    col, label, fmt = {"Landslide chance 2027": ("landslide_chance", "chance of landslide-threat days", "{:.0%}"),
                       "Heavy monsoon chance": ("p_heavy", "chance of a heavy monsoon (>110% of normal)", "{:.0%}"),
                       "Expected monsoon rain": ("expected_rain", "expected June-September rain (mm)", "{:,.0f} mm")}[view]
    import branca.colormap as cm
    vals = tb.set_index("district")[col]
    scale = cm.LinearColormap(["#dbeafe", "#a78bfa", "#7c3aed", "#d62020"] if col != "expected_rain"
                              else ["#e0f2fe", "#60a5fa", "#1e3a8a"], vmin=float(vals.min()), vmax=float(vals.max()),
                              caption=label)
    m = folium.Map(location=[19.0, 76.5], zoom_start=6, tiles="CartoDB positron")
    gj = districts()
    for ft in gj["features"]:
        dd = ft["properties"]["district"]
        ft["properties"]["value"] = fmt.format(vals.get(dd, 0))
    folium.GeoJson(gj, style_function=lambda ft: dict(fillColor=scale(vals.get(ft["properties"]["district"], 0)),
                                                       color="#1e3a8a", weight=0.7, fillOpacity=0.75),
                   tooltip=folium.GeoJsonTooltip(["district", "value"], aliases=["District", view])).add_to(m)
    scale.add_to(m)
    st_folium(m, height=520, use_container_width=True, returned_objects=[], key="outlook_map")

    st.subheader("District outlook for 2027")
    show = tb.sort_values("landslide_chance", ascending=False)[
        ["district", "risk", "landslide_chance", "p_heavy", "p_normal", "p_low", "expected_rain", "heavy_days",
         "past_landslides"]].copy()
    for k in ("landslide_chance", "p_heavy", "p_normal", "p_low"):
        show[k] = (show[k] * 100).round(0)
    show.columns = ["District", "Landslide risk", "Landslide chance %", "Heavy rain %", "Normal %", "Low rain %",
                    "Expected rain (mm)", "Heavy-rain days", "Past landslides"]
    st.dataframe(show.round(0).style.map(lambda v: f"background-color:{RISK_COLORS[v]};color:white"
                                         if v in RISK_COLORS else "", subset=["Landslide risk"]),
                 hide_index=True, width="stretch", height=420)

    st.subheader("Look at one district")
    dist = st.selectbox("District", top.district.tolist())
    r = tb.set_index("district").loc[dist]
    a, b, c, d = st.columns(4)
    a.metric("Landslide chance 2027", f"{r.landslide_chance:.0%}", r.risk, delta_color="off")
    b.metric("Expected monsoon rain", f"{r.expected_rain:,.0f} mm", f"{r.trend_mm_per_year:+.0f} mm / year trend")
    c.metric("Heavy / normal / low", f"{r.p_heavy:.0%} / {r.p_normal:.0%} / {r.p_low:.0%}")
    d.metric("Heavy-rain days expected", f"{r.heavy_days:.0f}")
    y = yearly[yearly.district == dist]
    proj = pd.DataFrame(dict(year=[2027], rain=[r.expected_rain], kind=["2027 projection"]))
    bars = alt.Chart(y.assign(kind="observed")).mark_bar(color="#60a5fa", cornerRadiusTopLeft=4,
                                                          cornerRadiusTopRight=4).encode(
        x=alt.X("year:O", title=None), y=alt.Y("rain:Q", title="June-September rain (mm)"),
        tooltip=["year", alt.Tooltip("rain:Q", format=",.0f"), "heavy_days", "threat_days"])
    pt = alt.Chart(proj).mark_bar(color="#7c3aed", cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x="year:O", y="rain:Q", tooltip=["kind", alt.Tooltip("rain:Q", format=",.0f")])
    mo = monthly[monthly.district == dist].groupby("month")[["heavy", "threat"]].mean().reset_index()
    mo["month"] = mo.month.map({6: "June", 7: "July", 8: "August", 9: "September"})
    mo = mo.melt("month", var_name="what", value_name="chance")
    mo["what"] = mo.what.map({"heavy": "heavy-rain day", "threat": "landslide-threat day"})
    c1, c2 = st.columns(2)
    with c1:
        st.altair_chart(chart_style((bars + pt).properties(height=280, title=f"{dist}: monsoon rain, 2016-2027")),
                        width="stretch")
    with c2:
        st.altair_chart(chart_style(alt.Chart(mo).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("month:N", sort=["June", "July", "August", "September"], title=None),
            xOffset="what:N", y=alt.Y("chance:Q", axis=alt.Axis(format="%"), title="Chance in 2027"),
            color=alt.Color("what:N", scale=alt.Scale(range=["#60a5fa", "#d62020"]), title=None),
            tooltip=["month", "what", alt.Tooltip("chance:Q", format=".0%")]).properties(
            height=280, title="Chance by month")), width="stretch")
    text = (f"2027 MONSOON OUTLOOK - {dist} district\n"
            f"Landslide risk: {r.risk} ({r.landslide_chance:.0%} chance of landslide-threat days)\n"
            f"Rain: {r.p_heavy:.0%} chance heavy, {r.p_normal:.0%} normal, {r.p_low:.0%} low; "
            f"expected {r.expected_rain:,.0f} mm in June-September.\n"
            f"Riskiest months: " + ", ".join(mo[mo.what == "landslide-threat day"].sort_values("chance").month.tail(2)[::-1]))
    message_card(text, {"Low": "Green", "Moderate": "Yellow", "High": "Orange", "Very high": "Red"}[r.risk],
                 key="outlook_msg", note="Outlook summary")
    st.caption("How it works: for every district the rainfall of the last 10 monsoons (ERA5) is run through the same "
               "landslide model as the main page, on its most landslide-prone terrain. Expected rain uses the 10-year "
               "trend; heavy/low chances assume the year-to-year spread stays the same; landslide chance is the "
               "chance of at least one Orange or Red day (Poisson). This is a statistical outlook from past data, "
               "not a weather forecast.")




# ============================================================== languages
LANGS = ["English", "मराठी (Marathi)", "हिंदी (Hindi)"]
TR = {
    "English": dict(
        levels={l: l.upper() for l in LEVELS},
        head="⚠️ LANDSLIDE {L} WARNING - {place}", when="Expected: {d}", why="Reason", todo="What to do",
        actions=ACTIONS, safe="Nearest safe places", km="km",
        help="Emergency: 112 · Disaster control room: 1077 · Ambulance: 108",
        r_rain="{a:.0f} mm rain in 3 days, {b:.0f} mm in 15 days",
        r_p="rain trigger chance {p:.0f}% (learned from past Maharashtra landslides)",
        r_ed="rain is {x:.1f}x the landslide rainfall threshold",
        r_s="{s} slope susceptibility (slope {a:.0f}°, relief {r:.0f} m)", susc=["low", "moderate", "high"],
        r_move="cracks / ground movement reported",
        kinds=dict(shelter="Shelter", hospital="Hospital", police="Police", fire="Fire station"),
        types=dict(school="School (relief camp)", college="College (relief camp)", community_centre="Community hall",
                   townhall="Gram panchayat / town hall", assembly_point="Assembly point", shelter="Shelter",
                   hospital="Hospital", clinic="Health centre", police="Police station", fire_station="Fire station")),
    "मराठी (Marathi)": dict(
        levels={"Green": "हिरवा", "Yellow": "पिवळा", "Orange": "नारिंगी", "Red": "लाल"},
        head="⚠️ दरड कोसळण्याचा {L} इशारा - {place}", when="अपेक्षित दिवस: {d}", why="कारण", todo="काय करावे",
        actions={"Green": "धोका नाही. हवामानावर लक्ष ठेवा.",
                 "Yellow": "सावध रहा. उतारांवर भेगा, फुगलेली जमीन किंवा गढूळ पाणी दिसते का ते पाहा. गटारे साफ ठेवा.",
                 "Orange": "स्थलांतरासाठी तयार रहा. घाट रस्त्यांवर प्रवास टाळा. आपत्कालीन साहित्य तयार ठेवा.",
                 "Red": "तीव्र उताराखाली राहणाऱ्या लोकांनी लगेच सुरक्षित ठिकाणी जावे. घाट रस्ते बंद करा. "
                        "तालुका नियंत्रण कक्षाला कळवा."},
        safe="जवळची सुरक्षित ठिकाणे", km="किमी",
        help="आपत्कालीन: 112 · आपत्ती नियंत्रण कक्ष: 1077 · रुग्णवाहिका: 108",
        r_rain="गेल्या 3 दिवसांत {a:.0f} मिमी पाऊस, 15 दिवसांत {b:.0f} मिमी",
        r_p="पावसामुळे दरड कोसळण्याची शक्यता {p:.0f}%",
        r_ed="पाऊस धोक्याच्या पातळीच्या {x:.1f} पट",
        r_s="डोंगर उताराचा धोका {s} (उतार {a:.0f}°)", susc=["कमी", "मध्यम", "जास्त"],
        r_move="जमिनीला भेगा / हालचाल नोंदवली",
        kinds=dict(shelter="निवारा", hospital="रुग्णालय", police="पोलीस", fire="अग्निशमन केंद्र"),
        types=dict(school="शाळा (मदत केंद्र)", college="महाविद्यालय (मदत केंद्र)", community_centre="समाज मंदिर / सभागृह",
                   townhall="ग्रामपंचायत / नगर भवन", assembly_point="एकत्र येण्याचे ठिकाण", shelter="निवारा",
                   hospital="रुग्णालय", clinic="आरोग्य केंद्र", police="पोलीस ठाणे", fire_station="अग्निशमन केंद्र")),
    "हिंदी (Hindi)": dict(
        levels={"Green": "हरा", "Yellow": "पीला", "Orange": "नारंगी", "Red": "लाल"},
        head="⚠️ भूस्खलन {L} चेतावनी - {place}", when="संभावित दिन: {d}", why="कारण", todo="क्या करें",
        actions={"Green": "कोई खतरा नहीं। मौसम पर नज़र रखें।",
                 "Yellow": "सतर्क रहें। ढलानों पर दरारें, उभरी ज़मीन या मटमैला पानी देखें। नालियाँ साफ रखें।",
                 "Orange": "जगह छोड़ने के लिए तैयार रहें। घाट रास्तों पर यात्रा न करें। आपातकालीन सामान तैयार रखें।",
                 "Red": "खड़ी ढलान के नीचे रहने वाले लोग तुरंत सुरक्षित जगह जाएँ। घाट रास्ते बंद करें। "
                        "तालुका नियंत्रण कक्ष को सूचित करें।"},
        safe="नज़दीकी सुरक्षित स्थान", km="किमी",
        help="आपातकाल: 112 · आपदा नियंत्रण कक्ष: 1077 · एम्बुलेंस: 108",
        r_rain="पिछले 3 दिनों में {a:.0f} मिमी बारिश, 15 दिनों में {b:.0f} मिमी",
        r_p="बारिश से भूस्खलन की संभावना {p:.0f}%",
        r_ed="बारिश खतरे की सीमा से {x:.1f} गुना",
        r_s="ढलान का खतरा {s} (ढलान {a:.0f}°)", susc=["कम", "मध्यम", "अधिक"],
        r_move="ज़मीन में दरारें / हलचल की सूचना",
        kinds=dict(shelter="आश्रय", hospital="अस्पताल", police="पुलिस", fire="फायर स्टेशन"),
        types=dict(school="स्कूल (राहत शिविर)", college="कॉलेज (राहत शिविर)", community_centre="सामुदायिक भवन",
                   townhall="ग्राम पंचायत / नगर भवन", assembly_point="एकत्रित होने का स्थान", shelter="आश्रय",
                   hospital="अस्पताल", clinic="स्वास्थ्य केंद्र", police="पुलिस थाना", fire_station="फायर स्टेशन")),
}


def lang():
    return st.session_state.get("lang", "English")


def rain_facts(row, s, movement=False):
    return dict(r3=float(row.r3), r15=float(row.r15), p=float(row.p_trigger), ed=float(row.ed_ratio),
                susc=int(s.level), slope=float(s.slope_mean), relief=float(s.relief), move=bool(movement))


def reason_lines(f, lg):
    T = TR[lg]
    out = [T["r_rain"].format(a=f["r3"], b=f["r15"]), T["r_p"].format(p=f["p"] * 100)]
    if f["ed"] >= 1:
        out.append(T["r_ed"].format(x=f["ed"]))
    out.append(T["r_s"].format(s=T["susc"][f["susc"]], a=f["slope"], r=f["relief"]))
    if f["move"]:
        out.append(T["r_move"])
    return out


def directions(lat, lon):
    return f"https://www.google.com/maps/dir/?api=1&destination={lat:.5f},{lon:.5f}&travelmode=walking"


def build_warning(place, level, day, facts, safe=None, lg=None):
    lg = lg or lang()
    T = TR[lg]
    d = f"{pd.Timestamp(day):%A %d %b %Y}" if lg == "English" else f"{pd.Timestamp(day):%d/%m/%Y}"
    lines = [T["head"].format(L=T["levels"][level], place=place), T["when"].format(d=d),
             f"{T['why']}: {'; '.join(reason_lines(facts, lg))}.", f"{T['todo']}: {T['actions'][level]}"]
    if safe:
        lines.append(f"\n📍 {T['safe']}:")
        for k in ("shelter", "hospital", "police"):
            if k in safe:
                r = safe[k]
                lines.append(f"• {T['kinds'][k]}: {place_name(r, lg)} ({r['km']:.1f} {T['km']}) "
                             f"https://maps.google.com/?q={r['lat']:.5f},{r['lon']:.5f}")
    lines.append(f"\n☎️ {T['help']}")
    return "\n".join(lines)


# ============================================================== safe places (OpenStreetMap)
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]


def overpass(q):
    key = CACHE / ("osm_" + hashlib.md5(q.encode()).hexdigest())
    if key.exists() and time.time() - key.stat().st_mtime < 14 * 86400:
        return json.loads(key.read_bytes())
    for url in OVERPASS * 2:
        try:
            r = requests.post(url, data={"data": q}, timeout=60,
                              headers={"User-Agent": "maharashtra-landslide-ews/1.0 (student project)"})
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                key.write_bytes(r.content)
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2)
    if key.exists():
        return json.loads(key.read_bytes())
    raise RuntimeError("OpenStreetMap server is busy. Try again in a minute.")


def km_between(lat, lon, lats, lons):
    p = np.radians
    a = np.sin(p(lats - lat) / 2) ** 2 + np.cos(p(lat)) * np.cos(p(lats)) * np.sin(p(lons - lon) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _kind(t):
    a, e, h = t.get("amenity", ""), t.get("emergency", ""), t.get("healthcare", "")
    if a in ("hospital",) or h == "hospital":
        return "hospital", "hospital"
    if a in ("clinic", "doctors") or h in ("centre", "clinic"):
        return "hospital", "clinic"
    if a == "police":
        return "police", "police"
    if a == "fire_station":
        return "fire", "fire_station"
    if e == "assembly_point":
        return "shelter", "assembly_point"
    if a == "shelter" or t.get("social_facility") == "shelter":
        if t.get("shelter_type") in ("public_transport", "picnic_shelter", "lean_to", "weather_shelter", "sun_shelter"):
            return None, None
        return "shelter", "shelter"
    if a in ("community_centre", "townhall", "school", "college"):
        return "shelter", a
    return None, None


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def safe_places(lat, lon):
    """Shelters / relief camps, hospitals, police and fire stations around a place, checked for steep ground."""
    rows = []
    for radius in (6000, 20000):
        sel = ('amenity~"^(hospital|clinic|doctors|police|fire_station|shelter|community_centre|townhall|school|college)$"',
               'emergency="assembly_point"', 'social_facility="shelter"', 'healthcare~"^(hospital|centre|clinic)$"')
        body = "".join(f'nwr[{s}](around:{radius},{lat:.5f},{lon:.5f});' for s in sel)
        js = overpass(f"[out:json][timeout:50];({body});out center tags 600;")
        rows = []
        for e in js.get("elements", []):
            t = e.get("tags", {})
            kind, typ = _kind(t)
            la, lo = e.get("lat", e.get("center", {}).get("lat")), e.get("lon", e.get("center", {}).get("lon"))
            if kind and la is not None:
                rows.append(dict(kind=kind, type=typ, name=t.get("name:en") or t.get("name") or "",
                                 name_mr=t.get("name:mr") or t.get("name") or "", name_hi=t.get("name:hi") or t.get("name") or "",
                                 phone=t.get("phone") or t.get("contact:phone") or "", lat=la, lon=lo))
        got = {r["kind"] for r in rows}
        if {"shelter", "hospital", "police"} <= got:
            break
    df = pd.DataFrame(rows, columns=["kind", "type", "name", "name_mr", "name_hi", "phone", "lat", "lon"])
    if df.empty:
        return df
    df["km"] = km_between(lat, lon, df.lat.values, df.lon.values)
    df = df.sort_values("km").drop_duplicates(["kind", "name", "type"]).groupby("kind").head(25).reset_index(drop=True)
    df["slope"], df["safe_ground"] = np.nan, True
    check = df[df.kind.isin(["shelter", "hospital"])].groupby("kind").head(12).index
    try:
        t = terrain(df.loc[check, "lat"], df.loc[check, "lon"])
        df.loc[check, "slope"] = t.slope_centre.values.round(0)
        df.loc[check, "safe_ground"] = ((t.slope_centre < 15) & (t.slope_mean < 20)).values
    except Exception:
        pass
    return df.sort_values(["kind", "km"]).reset_index(drop=True)


def place_name(r, lg=None):
    lg = lg or lang()
    n = r.get("name_mr") if lg.startswith("मराठी") else r.get("name_hi") if lg.startswith("हिंदी") else r.get("name")
    return n or TR[lg]["types"].get(r["type"], r["type"])


def nearest_safe(sp):
    if sp is None or sp.empty:
        return {}
    out = {}
    for k in ("shelter", "hospital", "police", "fire"):
        d = sp[sp.kind == k]
        if len(d):
            ok = d[d.safe_ground]
            out[k] = (ok if len(ok) else d).iloc[0].to_dict()
    return out


ICONS = dict(shelter=("green", "home"), hospital=("red", "plus-sign"), police=("darkblue", "flag"),
             fire=("orange", "fire"))


def evacuation_tab(loc, sp, level):
    T = TR[lang()]
    if sp is None:
        st.warning("Could not reach OpenStreetMap right now, so safe places can't be shown. Try again in a minute.")
        return
    best = nearest_safe(sp)
    st.markdown(f"<div class='card'><b>Where to go from {loc['name']}</b><br>Nearest shelter or relief camp on flat "
                "ground, hospital, police and fire station (OpenStreetMap). Distances are straight-line; "
                "the button opens walking directions from your phone's location.</div>", unsafe_allow_html=True)
    cols = st.columns(4)
    for c, k in zip(cols, ("shelter", "hospital", "police", "fire")):
        with c:
            if k in best:
                r = best[k]
                flag = "" if r["safe_ground"] else "<br><span style='color:#d62020'>⚠️ on sloping ground</span>"
                st.markdown(f"<div class='card' style='min-height:150px'><div style='font-size:1.6rem'>"
                            f"{dict(shelter='🏫', hospital='🏥', police='🚓', fire='🚒')[k]}</div>"
                            f"<b>{T['kinds'][k]}</b><br>{place_name(r)}<br><span style='color:#7c3aed'>"
                            f"{T['types'].get(r['type'], '')}</span><br><b>{r['km']:.1f} km</b>"
                            + (f" · ☎️ {r['phone']}" if r["phone"] else "") + f"{flag}</div>", unsafe_allow_html=True)
                st.link_button("🧭 Directions", directions(r["lat"], r["lon"]), width="stretch")
            else:
                st.markdown(f"<div class='card' style='min-height:150px'><b>{T['kinds'][k]}</b><br>"
                            "None mapped within 20 km</div>", unsafe_allow_html=True)
    m = folium.Map(location=[loc["lat"], loc["lon"]], zoom_start=13, tiles="OpenStreetMap")
    folium.Circle([loc["lat"], loc["lon"]], radius=500, color=COLORS[level], fill=True, fill_opacity=0.15,
                  tooltip="500 m around the selected place").add_to(m)
    folium.Marker([loc["lat"], loc["lon"]], tooltip=loc["name"],
                  icon=folium.Icon(color="black", icon="warning-sign")).add_to(m)
    for k, (colr, icon) in ICONS.items():
        fg = folium.FeatureGroup(name=T["kinds"][k])
        for r in sp[sp.kind == k].head(15).to_dict("records"):
            folium.Marker([r["lat"], r["lon"]], icon=folium.Icon(color=colr, icon=icon),
                          tooltip=f"{place_name(r)} · {r['km']:.1f} km",
                          popup=folium.Popup(f"<b>{place_name(r)}</b><br>{T['types'].get(r['type'], '')}<br>"
                                             f"{r['km']:.1f} km<br><a href='{directions(r['lat'], r['lon'])}' "
                                             f"target='_blank'>Directions</a>", max_width=250)).add_to(fg)
        fg.add_to(m)
    for k in ("shelter", "hospital"):
        if k in best:
            folium.PolyLine([[loc["lat"], loc["lon"]], [best[k]["lat"], best[k]["lon"]]], color="#7c3aed",
                            weight=3, dash_array="6").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    st_folium(m, height=480, use_container_width=True, returned_objects=[], key="evac_map")
    t = sp[["kind", "type", "name", "km", "slope", "safe_ground", "phone"]].copy()
    t["kind"] = t.kind.map(T["kinds"])
    t["type"] = t.type.map(lambda v: T["types"].get(v, v))
    t["name"] = [place_name(r) for r in sp.to_dict("records")]
    with st.expander("All mapped safe places nearby"):
        st.dataframe(t.rename(columns={"kind": "what", "km": "distance (km)", "slope": "slope (°)",
                                       "safe_ground": "flat ground"}).round(1), hide_index=True, width="stretch")
    st.markdown("<div class='card'>☎️ <b>Emergency numbers</b>: 112 (all emergencies) · 1077 (district disaster "
                "control room) · 1070 (state control room) · 108 (ambulance) · 101 (fire)</div>", unsafe_allow_html=True)


# ============================================================== user settings
PREFS_FILE = Path("prefs.json")


def prefs():
    try:
        return json.loads(PREFS_FILE.read_text()).get(st.session_state.user, {})
    except Exception:
        return {}


def save_prefs(**kw):
    try:
        allp = json.loads(PREFS_FILE.read_text())
    except Exception:
        allp = {}
    allp.setdefault(st.session_state.user, {}).update(kw)
    PREFS_FILE.write_text(json.dumps(allp, ensure_ascii=False))


# ============================================================== safety guide page
GUIDE = {
    "English": [("🔍 Warning signs", ["New cracks in the ground, walls or roads", "Tilting trees, poles or fences",
                                      "Water suddenly turning muddy or springs appearing on a slope",
                                      "Rumbling sound, small rocks falling", "Doors and windows suddenly jamming"]),
                ("🎒 Before the monsoon", ["Know your nearest shelter and the safe route to it (see Evacuation tab)",
                                           "Keep an emergency kit: torch, phone charger/power bank, medicines, "
                                           "documents in a plastic bag, dry food, water",
                                           "Clear drains above and around the house",
                                           "Save numbers: 112, 1077 and your gram panchayat / talathi"]),
                ("🏃 During heavy rain / a landslide", ["On Orange or Red: move away from steep slopes and stream "
                                                        "channels, especially at night", "Move sideways, away from the "
                                                        "path of the slide, never down the valley",
                                                        "Do not drive on ghat roads", "Help children, elderly and "
                                                        "disabled people move first"]),
                ("🩹 After", ["Stay away from the slide area - more slides can follow", "Check for injured or trapped "
                              "people and call 112", "Report cracks or damaged roads to the taluka control room",
                              "Return home only when officials say it is safe"])],
    "मराठी (Marathi)": [("🔍 धोक्याची लक्षणे", ["जमीन, भिंती किंवा रस्त्यांना नवीन भेगा", "झाडे, खांब किंवा कुंपण कलणे",
                                              "पाणी अचानक गढूळ होणे किंवा उतारावर नवीन झरे दिसणे",
                                              "गडगडाटाचा आवाज, लहान दगड पडणे", "दारे-खिडक्या अचानक अडकणे"]),
                       ("🎒 पावसाळ्यापूर्वी", ["जवळचा निवारा आणि तिथे जाण्याचा सुरक्षित रस्ता माहित करून घ्या",
                                            "आपत्कालीन पिशवी: टॉर्च, चार्जर/पॉवर बँक, औषधे, प्लास्टिक पिशवीत कागदपत्रे, "
                                            "सुका खाऊ, पाणी", "घराच्या वर व आजूबाजूची गटारे साफ करा",
                                            "नंबर जतन करा: 112, 1077 आणि ग्रामपंचायत / तलाठी"]),
                       ("🏃 मुसळधार पाऊस / दरड कोसळताना", ["नारिंगी किंवा लाल इशाऱ्यावर तीव्र उतार आणि ओढ्यांपासून दूर जा, "
                                                         "विशेषतः रात्री", "दरडीच्या मार्गातून बाजूला जा, दरीकडे खाली नको",
                                                         "घाट रस्त्यांवर प्रवास करू नका",
                                                         "मुले, वृद्ध आणि दिव्यांगांना आधी सुरक्षित हलवा"]),
                       ("🩹 नंतर", ["दरड कोसळलेल्या भागापासून दूर रहा - पुन्हा दरड कोसळू शकते",
                                   "जखमी किंवा अडकलेले लोक आहेत का पाहा व 112 वर कॉल करा",
                                   "भेगा किंवा खराब रस्ते तालुका नियंत्रण कक्षाला कळवा",
                                   "अधिकाऱ्यांनी सांगितल्यावरच घरी परत या"])],
    "हिंदी (Hindi)": [("🔍 खतरे के संकेत", ["ज़मीन, दीवारों या सड़कों में नई दरारें", "पेड़, खंभे या बाड़ का झुकना",
                                          "पानी का अचानक मटमैला होना या ढलान पर नए झरने", "गड़गड़ाहट, छोटे पत्थर गिरना",
                                          "दरवाज़े-खिड़कियाँ अचानक अटकना"]),
                     ("🎒 मानसून से पहले", ["नज़दीकी आश्रय और वहाँ जाने का सुरक्षित रास्ता जान लें",
                                          "आपातकालीन बैग: टॉर्च, चार्जर/पावर बैंक, दवाइयाँ, प्लास्टिक में दस्तावेज़, "
                                          "सूखा खाना, पानी", "घर के ऊपर और आसपास की नालियाँ साफ करें",
                                          "नंबर सेव करें: 112, 1077 और ग्राम पंचायत / पटवारी"]),
                     ("🏃 भारी बारिश / भूस्खलन के दौरान", ["नारंगी या लाल चेतावनी पर खड़ी ढलान और नालों से दूर जाएँ, "
                                                        "खासकर रात में", "मलबे के रास्ते से बगल की ओर हटें, घाटी में नीचे नहीं",
                                                        "घाट रास्तों पर गाड़ी न चलाएँ",
                                                        "बच्चों, बुज़ुर्गों और दिव्यांगों को पहले सुरक्षित पहुँचाएँ"]),
                     ("🩹 बाद में", ["भूस्खलन वाले इलाके से दूर रहें - फिर से भूस्खलन हो सकता है",
                                    "घायल या फँसे लोगों को देखें और 112 पर कॉल करें",
                                    "दरारें या टूटी सड़कें तालुका नियंत्रण कक्ष को बताएँ",
                                    "अधिकारियों के कहने पर ही घर लौटें"])],
}


def guide_page():
    st.markdown("<div class='hero'><h1>🛟 Landslide Safety Guide</h1>"
                "<p>What to look for and what to do - in English, मराठी and हिंदी</p></div>", unsafe_allow_html=True)
    lg = st.radio("Language", LANGS, index=LANGS.index(lang()), horizontal=True, key="guide_lang")
    cols = st.columns(2)
    for i, (title, items) in enumerate(GUIDE[lg]):
        with cols[i % 2]:
            st.markdown(f"<div class='card' style='min-height:230px'><h4 style='margin:0 0 6px'>{title}</h4><ul>"
                        + "".join(f"<li>{x}</li>" for x in items) + "</ul></div>", unsafe_allow_html=True)
    text = "\n\n".join(f"{t}\n" + "\n".join(f"• {x}" for x in items) for t, items in GUIDE[lg])
    message_card(text + "\n\n☎️ " + TR[lg]["help"], "Yellow", key="guide_msg", note="Share this guide")
    st.markdown("<div class='card'>☎️ <b>Emergency numbers</b>: 112 · 1077 (district) · 1070 (state) · 108 (ambulance) · "
                "101 (fire)</div>", unsafe_allow_html=True)


# ============================================================== main page
def home_page():
    st.markdown("<div class='hero'><h1>⛰️ Maharashtra Landslide Early Warning</h1>"
                "<p>Live rainfall + 16-day forecast + terrain, with models learned from past Maharashtra landslides</p></div>",
                unsafe_allow_html=True)

    M = require_models()
    live_warnings_panel(M)
    if "loc" not in st.session_state:
        st.session_state.loc = dict(name="Irshalwadi, Khalapur (Raigad)", lat=18.93, lon=73.225)

    with st.sidebar:
        st.header("📍 Location")
        how = st.radio("Choose by", ["Search village / town", "District", "Coordinates", "Click on map"])
        if how == "Search village / town":
            q = st.text_input("Name", placeholder="e.g. Mahabaleshwar, Malshej, Khed")
            if q:
                res = search_place(q)
                if res:
                    labels = [f"{r['name']}, {r.get('admin3') or ''} {r.get('admin2') or ''}".strip(", ") for r in res]
                    i = st.selectbox("Results", range(len(res)), format_func=lambda k: labels[k])
                    if st.button("Use this place", type="primary"):
                        st.session_state.loc = dict(name=labels[i], lat=res[i]["latitude"], lon=res[i]["longitude"])
                else:
                    st.warning("Not found in Maharashtra.")
        elif how == "District":
            feats = districts()["features"]
            names = sorted(f["properties"]["district"] for f in feats)
            d = st.selectbox("District", names, index=names.index("Raigad"))
            if st.button("Use this district", type="primary"):
                p = shape(next(f["geometry"] for f in feats if f["properties"]["district"] == d)).representative_point()
                st.session_state.loc = dict(name=f"{d} district", lat=p.y, lon=p.x)
        elif how == "Coordinates":
            la = st.number_input("Latitude", 15.6, 22.1, float(st.session_state.loc["lat"]), format="%.4f")
            lo = st.number_input("Longitude", 72.6, 80.9, float(st.session_state.loc["lon"]), format="%.4f")
            if st.button("Use coordinates", type="primary"):
                if in_mh(la, lo):
                    st.session_state.loc = dict(name=f"{la:.4f}, {lo:.4f}", lat=la, lon=lo)
                else:
                    st.error("Outside Maharashtra.")
        else:
            st.caption("Open the Map tab and click a place.")
        mine = prefs().get("places", [])
        if mine:
            names = [p["name"] for p in mine]
            pick = st.selectbox("⭐ My places", ["(choose)"] + names)
            if pick != "(choose)" and st.button("Go to this place"):
                st.session_state.loc = dict(mine[names.index(pick)])
        cur = st.session_state.loc
        if cur["name"] in [p["name"] for p in mine]:
            if st.button("☆ Remove from my places"):
                save_prefs(places=[p for p in mine if p["name"] != cur["name"]])
                st.rerun()
        elif st.button("⭐ Save this place", help="Saved places are checked for warnings automatically"):
            save_prefs(places=mine + [dict(name=cur["name"], lat=cur["lat"], lon=cur["lon"])])
            st.rerun()
        st.divider()
        movement = st.checkbox("Cracks / ground movement reported here", help="Raises the level by one step.")
        replay_day = None
        if st.toggle("Replay a past date"):
            ex = st.selectbox("Known disaster", ["(pick a date)"] + list(EXAMPLES))
            if ex in EXAMPLES:
                la, lo, replay_day = EXAMPLES[ex]
                st.session_state.loc = dict(name=ex.split(" - ")[0], lat=la, lon=lo)
            else:
                replay_day = str(st.date_input("Date", date(2023, 7, 19), min_value=date(1995, 1, 1), max_value=date.today()))
        st.divider()
        st.caption(f"Models trained on {M['info']['n_train']} landslides, {M['info'].get('years', '')}. "
                   f"Rain data: ERA5 + Open-Meteo forecast, updated every 3 hours.")

    loc = st.session_state.loc
    st.caption(f"📍 **{loc['name']}** · {district_of(loc['lat'], loc['lon'])} district · {loc['lat']:.4f}, {loc['lon']:.4f}"
               + (f" · replay of **{pd.Timestamp(replay_day):%d %b %Y}**" if replay_day else ""))

    try:
        with st.spinner("Getting rainfall, forecast and terrain ..."):
            df, s = get_risk(M, loc["lat"], loc["lon"], movement, replay_day)
    except Exception as e:
        st.error(str(e))
        st.stop()

    try:
        with st.spinner("Finding shelters and hospitals nearby (OpenStreetMap) ..."):
            sp = safe_places(round(loc["lat"], 4), round(loc["lon"], 4))
    except Exception:
        sp = None
    t1, t5, t2, t3, t4 = st.tabs(["🚦 Risk", "🏃 Evacuation", "🌧️ Rainfall", "🗺️ Map", "📚 Accuracy & past landslides"])

    with t1:
        today = pd.Timestamp(replay_day) if replay_day else pd.Timestamp(date.today())
        now = df.loc[today]
        ahead = df[df.index >= today].head(3)
        worst = ahead.loc[ahead.level_idx.idxmax()]
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.markdown(f"<div class='level {now.level}' style='background:linear-gradient(135deg,{COLORS[now.level]},"
                        f"{COLORS[now.level]}cc)'><div>Today · {today:%d %b %Y}</div><div class='big'>{now.level}</div>"
                        f"<div>{ACTIONS[now.level]}</div></div>", unsafe_allow_html=True)
            why = "".join(f"<li>{r}</li>" for r in reasons(now, s)) + ("<li>ground movement reported</li>" if movement else "")
            st.markdown(f"<div class='card' style='margin-top:14px'><b>Why</b><ul style='margin:6px 0 0'>{why}</ul></div>",
                        unsafe_allow_html=True)
        with c2:
            a, b, c, d = st.columns(4)
            a.metric("Last 3 days", f"{now.r3:.0f} mm")
            b.metric("Last 30 days", f"{now.r30:.0f} mm")
            c.metric("Next 3 days", f"{df[df.index > today].head(3).rain_mm.sum():.0f} mm")
            d.metric("Susceptibility", SUSC[int(s.level)].title())
            a, b, c = st.columns(3)
            a.metric("Elevation", f"{s.elevation:.0f} m")
            b.metric("Average slope (±1 km)", f"{s.slope_mean:.0f}°")
            c.metric("Relief (±1 km)", f"{s.relief:.0f} m")
            st.markdown(f"<div class='card'><b>Highest level in the next 3 days: "
                        f"<span style='color:{COLORS[worst.level]}'>{worst.level}</span></b> ({worst.name:%a %d %b})</div>",
                        unsafe_allow_html=True)
        show = df[df.index >= today - pd.Timedelta(days=21)].reset_index(names="date")
        show["part"] = np.where(show.date > today, "forecast", "observed")
        chart = alt.Chart(show).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("date:T", title=None), y=alt.Y("rain_mm:Q", title="Daily rain (mm)"),
            color=alt.Color("level:N", scale=alt.Scale(domain=LEVELS, range=list(COLORS.values()))),
            opacity=alt.condition(alt.datum.part == "forecast", alt.value(0.5), alt.value(1)),
            tooltip=["date:T", "rain_mm:Q", "level:N", alt.Tooltip("p_trigger:Q", format=".0%")])
        st.altair_chart(chart_style(chart.properties(height=260, title="Last 3 weeks and coming days (faded = forecast)")),
                        width="stretch")
        best = nearest_safe(sp)
        if best:
            st.markdown("<div class='card'><b>🏃 Where to go</b> &nbsp; " + " &nbsp;·&nbsp; ".join(
                f"{dict(shelter='🏫', hospital='🏥', police='🚓', fire='🚒')[k]} {place_name(r)} <b>{r['km']:.1f} km</b>"
                for k, r in best.items() if k != "fire") + " &nbsp; (details in the Evacuation tab)</div>",
                unsafe_allow_html=True)
        text = build_warning(loc["name"], worst.level, worst.name, rain_facts(worst, s, movement), best)
        if worst.level_idx >= 2:
            message_card(text, worst.level, key="loc_msg",
                         note=("Replay of a past date" if replay_day else "Generated automatically from today's forecast")
                         + f" · {lang()}")
        else:
            with st.expander("Message for this place (no warning needed now)"):
                message_card(text, worst.level, key="loc_msg", note=lang())

    with t2:
        if replay_day:
            st.info("Rainfall forecast is for today; switch off replay to see it.")
        else:
            fc = df[df.index > pd.Timestamp(date.today())].reset_index(names="date")
            st.subheader("Next 16 days - weather model forecast")
            st.altair_chart(chart_style(alt.Chart(fc).mark_bar(color="#0284c7", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                            .encode(x=alt.X("date:T", title=None), y=alt.Y("rain_mm:Q", title="Rain (mm)"),
                                    tooltip=["date:T", "rain_mm:Q", "chance:Q"]).properties(height=230)), width="stretch")
            a, b = st.columns(2)
            a.metric("Forecast, next 7 days", f"{fc.head(7).rain_mm.sum():.0f} mm")
            b.metric("Forecast, next 16 days", f"{fc.rain_mm.sum():.0f} mm")
            st.subheader("Prediction from past data (machine learning)")
            if st.button("Train rainfall model for this place (2010 to last week)", type="primary"):
                with st.spinner("Downloading rain history and training ..."):
                    nxt7, normal, skill, curve, monthly = get_rain_ml(loc["lat"], loc["lon"], df[["rain_mm"]])
                a, b = st.columns(2)
                a.metric("Predicted rain, next 7 days", f"{nxt7:.0f} mm", f"{nxt7 - normal:+.0f} mm vs normal")
                b.metric("Normal for this week", f"{normal:.0f} mm")
                st.markdown(f"<div class='card'>Tested on 2022 to now (never seen in training): average error "
                            f"<b>{skill['mae']:.0f} mm</b> per week vs <b>{skill['mae_normal']:.0f} mm</b> for the normal "
                            f"guess, <b>{(1 - skill['mae'] / skill['mae_normal']) * 100:.0f}% better</b>.</div>",
                            unsafe_allow_html=True)
                cv = curve.tail(400).reset_index(names="date").melt("date", var_name="series", value_name="mm")
                st.altair_chart(chart_style(alt.Chart(cv).mark_line().encode(
                    x=alt.X("date:T", title=None), y=alt.Y("mm:Q", title="Next-7-day rain (mm)"),
                    color=alt.Color("series:N", scale=alt.Scale(range=["#64748b", "#0284c7", "#f97316"])))
                    .properties(height=250, title="Actual vs predicted next-7-day rain")), width="stretch")
                monthly.columns = [pd.Timestamp(2000, m, 1).strftime("%b") for m in monthly.columns]
                monthly.index = monthly.index.astype(str)
                st.dataframe(monthly.round(0), width="stretch")

    with t3:
        m = folium.Map(location=[19.0, 76.5], zoom_start=6)
        folium.GeoJson(districts(), style_function=lambda f: dict(color="#555", weight=1, fillOpacity=0),
                       tooltip=folium.GeoJsonTooltip(["district"])).add_to(m)
        for e in landslides().itertuples():
            folium.CircleMarker([e.lat, e.lon], radius=4, color="#8b0000", fill=True,
                                tooltip=f"{e.date:%d %b %Y} - {e.place}").add_to(m)
        folium.Marker([loc["lat"], loc["lon"]], tooltip=loc["name"]).add_to(m)
        st.caption("Red dots = past landslides. Click anywhere in Maharashtra to check that place.")
        res = st_folium(m, height=550, use_container_width=True, returned_objects=["last_clicked"], key="map")
        click = (res or {}).get("last_clicked")
        if click and click != st.session_state.get("last_click"):
            st.session_state.last_click = click
            if in_mh(click["lat"], click["lng"]):
                st.session_state.loc = dict(name=f"Map point {click['lat']:.3f}, {click['lng']:.3f}", lat=click["lat"], lon=click["lng"])
                st.rerun()

    with t4:
        info = M["info"]
        a, b, c = st.columns(3)
        a.metric("Rain model AUC, all years (leave-one-year-out)", f"{info['cv_auc']:.2f}")
        b.metric("Test on 2021-2025 (model trained up to 2020)", f"{info['test_auc']:.2f}" if info["test_auc"] else "-")
        c.metric(f"Susceptibility AUC ({info['susc'][0]})", f"{info['susc'][1][info['susc'][0]]:.2f}")
        rows = "".join(f"<tr><td><b style='color:{COLORS[l]}'>{l}</b></td><td>{info['caught'][l]:.0f}%</td>"
                       f"<td>{info['flagged'][l]:.0f}%</td></tr>" for l in LEVELS[1:])
        st.markdown(f"<div class='card'>"
                    f"<table style='margin-top:8px;width:100%'><tr><th>Rain level</th><th>Past landslide days caught</th>"
                    f"<th>Normal monsoon days flagged</th></tr>{rows}</table>"
                    f"<div style='margin-top:8px'>Rainfall threshold (5%): <b>E = {info['ed'][0]:.0f} × D^{info['ed'][1]:.2f}</b></div></div>",
                    unsafe_allow_html=True)
        if info.get("metrics"):
            mt = pd.DataFrame(info["metrics"]).T
            mt.index.name = "Warning at"
            mt = mt.reset_index()
            mt["Warning at"] = mt["Warning at"] + " or higher"
            st.subheader("Accuracy, precision, recall and F1")
            st.dataframe(mt.rename(columns={"accuracy": "Accuracy %", "precision": "Precision %", "recall": "Recall %",
                                            "f1": "F1 %", "tp": "Landslide days warned", "fn": "Landslide days missed",
                                            "fp": "False alarms", "tn": "Normal days, no warning"}).round(1),
                         hide_index=True, width="stretch")
            st.caption(f"Leave-one-year-out predictions on {info['n_days']:,} labelled April-November days, "
                       f"{info['n_train']} of them landslide days. Accuracy looks high only because landslide days are rare.")
        st.subheader("Landslides 2021-2025")
        st.dataframe(M["backtest"].style.map(lambda v: f"background-color:{COLORS[v]};color:white" if v in COLORS else ""),
                     hide_index=True, width="stretch")
        st.subheader("All past landslides")
        st.dataframe(landslides().sort_values("date", ascending=False), hide_index=True, width="stretch", height=300)
        if st.button("Retrain models"):
            MODEL_FILE.unlink()
            st.cache_data.clear()
            st.rerun()

    with t5:
        evacuation_tab(loc, sp, worst.level)


# ============================================================== pages
if "user" not in st.session_state:
    login_page()
    st.stop()

with st.sidebar:
    st.markdown(f"👤 Logged in as **{st.session_state.user}**")
    pr = prefs()
    if "lang" not in st.session_state:
        st.session_state.lang = pr.get("lang", "English")
    lg = st.selectbox("🗣️ Warning language", LANGS, index=LANGS.index(st.session_state.lang))
    if lg != st.session_state.lang:
        st.session_state.lang = lg
        save_prefs(lang=lg)
        st.rerun()
    with st.expander("📲 WhatsApp contact"):
        cn = st.text_input("Name", pr.get("contact", ""), placeholder="e.g. Sarpanch / family group")
        ph = st.text_input("Number with country code", pr.get("phone", ""), placeholder="919876543210")
        if st.button("Save contact"):
            save_prefs(contact=cn, phone="".join(ch for ch in ph if ch.isdigit()))
            st.rerun()
    if st.button("Log out"):
        for k in ("user", "lang"):
            st.session_state.pop(k, None)
        st.rerun()
    st.divider()

nav = st.navigation([st.Page(home_page, title="Live warning", icon="🚦", default=True),
                     st.Page(prediction_page, title="2027 Prediction", icon="🔮"),
                     st.Page(guide_page, title="Safety guide", icon="🛟")])
nav.run()
