"""Create the small files used by the demo app. Run the notebook first: this reads its working database.

    python build_app_data.py
"""
import json
import os
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SEED, N_TRAIN = 731, 1_500_000  # same settings as the notebook
WORK = Path(os.environ.get("TLC_WORK_DIR", Path.home() / "tlc_work"))
OUT = Path(__file__).resolve().parent / "app" / "assets"
FEATURES = ["hr", "hour_sin", "hour_cos", "dow", "is_holiday", "is_off", "pu", "dz", "pu_b", "do_b", "pu_airport", "do_airport", "same_zone",
            "l_lookup", "l_od", "l_miles", "l_n", "zone_pace", "city_pace", "l_expected", "pax_n", "pax_missing"]
TRIP_EDGES, MINUTE_EDGES = [20, 200, 2000], [8, 15, 25, 40]

OUT.mkdir(parents=True, exist_ok=True)
con = duckdb.connect(str(WORK / "tlc_v3.duckdb"), read_only=True)
con.execute(f"SET memory_limit='{os.environ.get('TLC_SCORE_MEMORY', '4GB')}'; SET preserve_insertion_order=false")
q = lambda sql: con.execute(sql).df()

# 1. History tables. Rare routes keep their count only, so nothing is shown from a handful of trips.
q("SELECT pu, dz, n::INT AS n, CASE WHEN n >= 20 THEN dur END::FLOAT AS dur, CASE WHEN n >= 20 THEN miles END::FLOAT AS miles FROM h_od ORDER BY 1, 2").to_parquet(OUT / "h_od.parquet", index=False)
q("SELECT pu, dz, is_off, band, dur::FLOAT AS dur FROM h_odb ORDER BY 1, 2, 3, 4").to_parquet(OUT / "h_odb.parquet", index=False)
q("SELECT pu_b, do_b, is_off, band, dur::FLOAT AS dur, miles::FLOAT AS miles FROM h_bb ORDER BY 1, 2, 3, 4").to_parquet(OUT / "h_bb.parquet", index=False)
q("SELECT pu, is_off, hr, pace::FLOAT AS pace FROM h_zone ORDER BY 1, 2, 3").to_parquet(OUT / "h_zone.parquet", index=False)
q("SELECT dow, hr, pace::FLOAT AS pace FROM h_city ORDER BY 1, 2").to_parquet(OUT / "h_city.parquet", index=False)
q("SELECT id, zone, z.borough, b FROM zones z JOIN boroughs USING (borough) ORDER BY id").to_csv(OUT / "zones.csv", index=False)
g = con.execute("SELECT approx_quantile(y, 0.5), approx_quantile(dist, 0.5) FROM trips WHERE split = 'history' AND status = 'kept'").fetchone()

# 2. The model: the notebook's boosted trees without recent traffic.
total = con.execute("SELECT count(*) FROM trips WHERE split = 'train' AND status = 'kept'").fetchone()[0]
h = f"hash(pickup, dropoff, pu, dz, vendor, dist, {SEED})"
train = q(f"SELECT {', '.join(f'CAST({c} AS FLOAT) AS {c}' for c in FEATURES + ['y'])} FROM features WHERE split = 'train' AND status = 'kept' AND {h} % 1000000 < {min(1.0, N_TRAIN / total) * 1e6:.0f} ORDER BY {h}, y")
model = HistGradientBoostingRegressor(loss="squared_error", max_leaf_nodes=127, max_iter=400, learning_rate=0.08, min_samples_leaf=50, early_stopping=False, random_state=SEED)
model.fit(train[FEATURES], np.log1p(train.y))
joblib.dump(model, OUT / "model.joblib", compress=3)

# 3. The 80% range: how far actual times fall from predictions, learned on validation months and checked on test months.
val = q(f"SELECT {', '.join(f'CAST({c} AS FLOAT) AS {c}' for c in FEATURES + ['y', 'od_n'])} FROM features WHERE split = 'validation' AND status = 'kept' AND {h} % 100 < 10")
p = np.maximum(np.expm1(model.predict(val[FEATURES])), 1.0)
v = pd.DataFrame({"n_bin": np.digitize(val.od_n, TRIP_EDGES), "m_bin": np.digitize(p, MINUTE_EDGES), "ratio": val.y / p})
spread = v.groupby(["n_bin", "m_bin"]).ratio.agg(trips="count", low=lambda r: r.quantile(0.1), high=lambda r: r.quantile(0.9)).reset_index()
full = pd.MultiIndex.from_product([range(4), range(5)], names=["n_bin", "m_bin"]).to_frame(index=False)
spread = full.merge(spread, how="left", on=["n_bin", "m_bin"])
wide = v.groupby("n_bin").ratio.quantile([0.1, 0.9]).unstack()
thin = spread.trips.fillna(0) < 200            # too few trips: use the range for all trip lengths at that familiarity
spread.loc[thin, "low"], spread.loc[thin, "high"] = spread.n_bin[thin].map(wide[0.1]), spread.n_bin[thin].map(wide[0.9])
spread.fillna({"trips": 0}).round(4).to_csv(OUT / "spread.csv", index=False)
cover = {}
for split in ("test", "shift"):
    s = q(f"SELECT od_n, p3s AS p, y FROM scored WHERE split = '{split}' AND status = 'kept' AND hash(day, pu, dz, y) % 100 < 10")
    s["n_bin"], s["m_bin"] = np.digitize(s.od_n, TRIP_EDGES), np.digitize(s.p, MINUTE_EDGES)
    s = s.merge(spread, on=["n_bin", "m_bin"]); cover[split] = float(((s.y >= s.p * s.low) & (s.y <= s.p * s.high)).mean())

# 4. Congestion pricing: median duration per route, 6 January to 31 March of each year.
W = "status = 'kept' AND strftime(pickup, '%m-%d') BETWEEN '01-06' AND '03-31'"
inside = "(SELECT pu FROM trips WHERE " + W + " AND year(pickup) = 2025 AND pu = dz GROUP BY pu HAVING count(*) >= 20 AND avg((coalesce(cbd_fee, 0) > 0)::INT) >= 0.9)"
routes = q(f'''SELECT pu, dz, CASE WHEN pu IN {inside} AND dz IN {inside} THEN 'Inside zone' WHEN pu IN {inside} OR dz IN {inside} THEN 'Crosses boundary' ELSE 'Never touches zone' END AS grp,
    {", ".join(f"count(*) FILTER (year(pickup) = {y})::INT AS n{y}, median(y) FILTER (year(pickup) = {y})::FLOAT AS m{y}" for y in (2023, 2024, 2025))}
    FROM trips WHERE {W} GROUP BY pu, dz HAVING n2024 >= 50 AND n2025 >= 50 ORDER BY pu, dz''')
routes.loc[routes.n2023 < 50, "m2023"] = np.nan
routes.to_parquet(OUT / "routes.parquet", index=False)

(OUT / "meta.json").write_text(json.dumps({"features": FEATURES, "median_minutes": round(g[0], 1), "median_miles": round(g[1], 1), "trip_edges": TRIP_EDGES, "minute_edges": MINUTE_EDGES,
    "range_coverage": {k: round(c, 3) for k, c in cover.items()}}, indent=2), encoding="utf-8")
for f in sorted(OUT.iterdir()):
    print(f"{f.name:16} {f.stat().st_size / 1e6:.2f} MB")
print("80% range covers:", cover)
