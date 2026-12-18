import hashlib, io, json, time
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
    return model, cut, dict(cv_auc=float(roc_auc_score(t.label, p_cv)),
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
             backtest=pd.DataFrame(bt), version=3)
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


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def state_risk(_M, step=0.4):
    """Today's level on a ~45 km grid over Maharashtra (one Open-Meteo request for all points)."""
    pts = [(la, lo) for la in np.arange(15.8, 22.1, step) for lo in np.arange(72.8, 80.9, step) if in_mh(la, lo)]
    lats, lons = [round(p[0], 2) for p in pts], [round(p[1], 2) for p in pts]
    js = fetch(FORECAST, dict(latitude=",".join(map(str, lats)), longitude=",".join(map(str, lons)), past_days=31,
                              forecast_days=3, daily="precipitation_sum", timezone=TZ),
               max_age=3 * 3600, weight=len(pts) * 34 / 14)
    js = js if isinstance(js, list) else [js]
    terr = terrain(lats, lons)
    s_lvl = np.digitize(_M["susc_model"].predict_proba(terr[TERR_F].values)[:, 1], _M["susc_cut"])
    today = pd.Timestamp(date.today())
    rows = []
    for k, d in enumerate(js):
        rain = pd.Series(d["daily"]["precipitation_sum"], index=pd.to_datetime(d["daily"]["time"]), dtype=float).fillna(0)
        f = rain_features(rain)
        p = _M["rain_model"].predict_proba(logx(f))[:, 1]
        r_lvl = np.digitize(p, _M["rain_cut"])
        lvl = np.clip(r_lvl + s_lvl[k] - 2, 0, 3)[f.index >= today]
        rows.append(dict(lat=lats[k], lon=lons[k], level_idx=int(lvl.max()), rain_3d=float(rain[rain.index >= today].sum()),
                         district=district_of(lats[k], lons[k])))
    out = pd.DataFrame(rows)
    out["level"] = out.level_idx.map(dict(enumerate(LEVELS)))
    return out


# ============================================================== look and feel
CSS = """
<style>
@keyframes fadeUp {from {opacity: 0; transform: translateY(14px);} to {opacity: 1; transform: none;}}
@keyframes pulse {0%, 100% {box-shadow: 0 0 0 0 rgba(214, 32, 32, .45);} 50% {box-shadow: 0 0 0 14px rgba(214, 32, 32, 0);}}
.stApp {background: linear-gradient(180deg, #e0f2fe 0%, #bae6fd 45%, #e0f2fe 100%); background-attachment: fixed;}
[data-testid="stHeader"] {background: transparent;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp td, .stApp th {color: #1e3a8a;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, [data-testid="stSidebar"] h2 {color: #6d28d9 !important;}
.stApp b, .stApp strong {color: #5b21b6;}
[data-testid="stMetricLabel"] p {color: #7c3aed !important; font-weight: 600;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {color: #1e3a8a !important;}
[data-testid="stCaptionContainer"] p {color: #3b4a8f !important;}
.stTabs button[data-baseweb="tab"] p {color: #1e3a8a; font-weight: 600;}
.stTabs button[aria-selected="true"] p {color: #7c3aed !important;}
[data-testid="stSidebar"] label p {color: #1e3a8a !important;}
[data-testid="stSidebar"] {background: rgba(255, 255, 255, .72); backdrop-filter: blur(10px);
    border-right: 1px solid rgba(2, 132, 199, .15);}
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
        gridColor="#cfe8f7", labelColor="#1e3a8a", titleColor="#6d28d9").configure_title(color="#6d28d9").configure_legend(
        labelColor="#1e3a8a", titleColor="#6d28d9")


# ============================================================== app
st.markdown("<div class='hero'><h1>⛰️ Maharashtra Landslide Early Warning</h1>"
            "<p>Live rainfall + 16-day forecast + terrain, with models learned from past Maharashtra landslides</p></div>",
            unsafe_allow_html=True)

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
if M.get("version") != 3:          # models from an older version of the app: train again
    MODEL_FILE.unlink()
    st.rerun()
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

t1, t2, t3, t4 = st.tabs(["🚦 Risk", "🌧️ Rainfall", "🗺️ Map", "📚 Accuracy & past landslides"])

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
    if worst.level_idx >= 2:
        text = (f"LANDSLIDE {worst.level.upper()} ALERT - {loc['name']} - {worst.name:%d %b %Y}\n"
                f"Reason: {'; '.join(reasons(worst, s))}.\nWhat to do: {ACTIONS[worst.level]}")
        st.warning("Alert message ready")
        st.code(text, language=None)
        a, b = st.columns(2)
        a.link_button("Send on WhatsApp", "https://wa.me/?text=" + quote(text), width="stretch")
        b.link_button("Send as SMS", "sms:?body=" + quote(text), width="stretch")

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
    from folium.plugins import HeatMap
    layer = st.radio("Heat map", ["Today's landslide risk (whole state)", "Where past landslides happened"],
                     horizontal=True)
    m = folium.Map(location=[18.9, 76.2], zoom_start=6, tiles="CartoDB positron")
    folium.GeoJson(districts(), name="Districts",
                   style_function=lambda f: dict(color="#0369a1", weight=0.8, fillOpacity=0),
                   tooltip=folium.GeoJsonTooltip(["district"])).add_to(m)
    grid = None
    if layer.startswith("Today"):
        try:
            with st.spinner("Checking ~180 places across Maharashtra (first time ~30 s) ..."):
                grid = state_risk(M)
            HeatMap([[r.lat, r.lon, 0.15 + r.level_idx / 3] for r in grid.itertuples()], name="Risk today",
                    radius=38, blur=30, min_opacity=0.35, max_zoom=8,
                    gradient={0.2: "#2e9e44", 0.45: "#e6b800", 0.7: "#f07c00", 1.0: "#d62020"}).add_to(m)
        except Exception as e:
            st.error(f"Could not build the risk map: {e}")
    else:
        ls = landslides()
        HeatMap(ls[["lat", "lon"]].values.tolist(), name="Past landslides", radius=22, blur=18, min_opacity=0.3,
                gradient={0.2: "#38bdf8", 0.5: "#f59e0b", 0.8: "#ef4444", 1.0: "#7f1d1d"}).add_to(m)
        for e in ls.itertuples():
            folium.CircleMarker([e.lat, e.lon], radius=3, color="#7f1d1d", fill=True, weight=1,
                                tooltip=f"{e.date:%d %b %Y} - {e.place}").add_to(m)
    folium.Marker([loc["lat"], loc["lon"]], tooltip=loc["name"],
                  icon=folium.Icon(color="blue", icon="map-marker", prefix="fa")).add_to(m)
    st.caption("Click anywhere in Maharashtra to check that place.")
    res = st_folium(m, height=560, use_container_width=True, returned_objects=["last_clicked"], key="map")
    click = (res or {}).get("last_clicked")
    if click and click != st.session_state.get("last_click"):
        st.session_state.last_click = click
        if in_mh(click["lat"], click["lng"]):
            st.session_state.loc = dict(name=f"Map point {click['lat']:.3f}, {click['lng']:.3f}", lat=click["lat"], lon=click["lng"])
            st.rerun()
    if grid is not None:
        top = (grid.groupby("district").agg(level_idx=("level_idx", "max"), rain=("rain_3d", "max"))
               .sort_values(["level_idx", "rain"], ascending=False).head(10).reset_index())
        top["level"] = top.level_idx.map(dict(enumerate(LEVELS)))
        st.markdown("**Districts with the highest level in the next 3 days**")
        st.dataframe(top[["district", "level", "rain"]].rename(columns={"rain": "max rain next 3 days (mm)"}).round(0)
                     .style.map(lambda v: f"background-color:{COLORS[v]};color:white" if v in COLORS else "",
                                subset=["level"]), hide_index=True, width="stretch")

with t4:
    info = M["info"]
    a, b, c = st.columns(3)
    a.metric("Rain model AUC, all years (leave-one-year-out)", f"{info['cv_auc']:.2f}")
    b.metric("Test on 2021-2025 (model trained up to 2020)", f"{info['test_auc']:.2f}" if info["test_auc"] else "-")
    c.metric(f"Susceptibility AUC ({info['susc'][0]})", f"{info['susc'][1][info['susc'][0]]:.2f}")
    rows = "".join(f"<tr><td><b style='color:{COLORS[l]}'>{l}</b></td><td>{info['caught'][l]:.0f}%</td>"
                   f"<td>{info['flagged'][l]:.0f}%</td></tr>" for l in LEVELS[1:])
    st.markdown(f"<div class='card'>Final models use <b>all {info['n_train']} landslide days ({info.get('years', '')})</b> "
                f"and {info['n_days']:,} normal days. Rain levels are set so few normal monsoon days are flagged:"
                f"<table style='margin-top:8px;width:100%'><tr><th>Rain level</th><th>Past landslide days caught</th>"
                f"<th>Normal monsoon days flagged</th></tr>{rows}</table>"
                f"<div style='margin-top:8px'>Rainfall threshold (5%): <b>E = {info['ed'][0]:.0f} × D^{info['ed'][1]:.2f}</b></div></div>",
                unsafe_allow_html=True)
    st.subheader("Landslides 2021-2025: what a model trained only up to 2020 would have said")
    st.dataframe(M["backtest"].style.map(lambda v: f"background-color:{COLORS[v]};color:white" if v in COLORS else ""),
                 hide_index=True, width="stretch")
    st.subheader("All past landslides")
    st.dataframe(landslides().sort_values("date", ascending=False), hide_index=True, width="stretch", height=300)
    if st.button("Retrain models"):
        MODEL_FILE.unlink()
        st.cache_data.clear()
        st.rerun()
