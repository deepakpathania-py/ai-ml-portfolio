"""Builds pickup-time features from small lookup tables and predicts trip duration.

The steps mirror the notebook, without the recent-traffic features, because a public demo has no live feed.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ASSETS = Path(__file__).resolve().parent / "assets"
AIRPORTS = {1, 132, 138}  # Newark, JFK, LaGuardia
MIN_TRIPS = 20            # fewer past trips than this is treated as noise
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def log1p32(x) -> float:
    """ln(1 + x) with the addition in single precision, exactly as DuckDB computed the training features."""
    return float(np.log(float(np.float32(1) + np.float32(x))))


def time_band(hour: int) -> int:
    return int(np.searchsorted([6, 10, 15, 19, 22], hour, side="right"))


class Predictor:
    def __init__(self, assets: Path = ASSETS):
        self.meta = json.loads((assets / "meta.json").read_text(encoding="utf-8"))
        self.model = joblib.load(assets / "model.joblib")
        self.zones = pd.read_csv(assets / "zones.csv").set_index("id")
        read = lambda name, keys: pd.read_parquet(assets / f"{name}.parquet").set_index(keys).to_dict("index")
        self.od = read("h_od", ["pu", "dz"])
        self.odb = read("h_odb", ["pu", "dz", "is_off", "band"])
        self.bb = read("h_bb", ["pu_b", "do_b", "is_off", "band"])
        self.zone = read("h_zone", ["pu", "is_off", "hr"])
        self.city = read("h_city", ["dow", "hr"])
        self.spread = pd.read_csv(assets / "spread.csv")

    def features(self, pu: int, dz: int, day: int, hour: int, holiday: bool, passengers: int = 1) -> dict:
        """day: 0 = Monday to 6 = Sunday."""
        dow = (day + 1) % 7  # the model was trained with 0 = Sunday
        off, band = int(holiday or dow in (0, 6)), time_band(hour)
        pu_b, do_b = int(self.zones.b[pu]), int(self.zones.b[dz])
        route = self.od.get((pu, dz), {"n": 0})
        known = route if route["n"] >= MIN_TRIPS else {}
        area = self.bb.get((pu_b, do_b, off, band), {})
        od_dur = known.get("dur", area.get("dur", self.meta["median_minutes"]))
        miles = known.get("miles", area.get("miles", self.meta["median_miles"]))
        lookup = self.odb.get((pu, dz, off, band), {}).get("dur")
        if lookup is None:
            lookup = od_dur
        city = self.city[(dow, hour)]["pace"]
        pace = self.zone.get((pu, off, hour), {}).get("pace", city)
        angle = 2 * np.pi * hour / 24
        return {
            "hr": hour, "hour_sin": np.sin(angle), "hour_cos": np.cos(angle), "dow": dow, "is_holiday": int(holiday), "is_off": off,
            "pu": pu, "dz": dz, "pu_b": pu_b, "do_b": do_b, "pu_airport": int(pu in AIRPORTS), "do_airport": int(dz in AIRPORTS), "same_zone": int(pu == dz),
            "l_lookup": log1p32(lookup), "l_od": log1p32(od_dur), "l_miles": log1p32(miles), "l_n": np.log1p(route["n"]),
            "zone_pace": pace, "city_pace": city, "l_expected": log1p32(np.float32(miles) * np.float32(pace)), "pax_n": passengers, "pax_missing": 0,
            "lookup": lookup, "past_trips": int(route["n"]), "miles": miles,
            # False when neither the route nor the two boroughs have enough history: only a citywide average is left.
            "supported": bool(known or area),
        }

    def predict(self, rows: list[dict]) -> pd.DataFrame:
        """Adds the model estimate and an 80% range to each feature row."""
        d = pd.DataFrame(rows)
        x = d[self.meta["features"]].astype("float32")
        d["minutes"] = np.maximum(np.expm1(self.model.predict(x)), 1.0)
        n_bin = np.digitize(d.past_trips, self.meta["trip_edges"])
        m_bin = np.digitize(d.minutes, self.meta["minute_edges"])
        key = self.spread.set_index(["n_bin", "m_bin"])
        d["low"] = [m * key.low[(a, b)] for m, a, b in zip(d.minutes, n_bin, m_bin)]
        d["high"] = [m * key.high[(a, b)] for m, a, b in zip(d.minutes, n_bin, m_bin)]
        return d

    def day_profile(self, pu: int, dz: int, day: int, holiday: bool, passengers: int = 1) -> pd.DataFrame:
        return self.predict([self.features(pu, dz, day, h, holiday, passengers) for h in range(24)])
