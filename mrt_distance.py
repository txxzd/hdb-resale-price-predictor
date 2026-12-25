"""Straight-line distance from each HDB flat to the nearest MRT/LRT station open at the time of sale.

Coordinates come from OneMap and are cached in data/. To build or resume the caches:

    python mrt_distance.py
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
SALES_CSV = ROOT / "data/Resale flat prices based on registration date from Jan-2017 onwards.csv"
ADDRESS_CSV = ROOT / "data/address_coords.csv"
STATION_CSV = ROOT / "data/stations.csv"

SEARCH_URL = "https://www.onemap.gov.sg/api/common/elastic/search"
SECONDS_PER_REQUEST = 0.25  # OneMap returns 429 when called much faster

ADDRESS_KEY = ["block", "street_name"]


def codes(line, first, last):
    return [f"{line}{n}" for n in range(first, last + 1)]


# Stations in service at some point during the data. Not included: CC18, TE10 and TE21 (never opened),
# TE30-31 and DT36-37 (open 2026-12-26), CC33-34 (platforms at Marina Bay NS27 and Bayfront DT16),
# BP14 (Ten Mile Junction, closed 2019-01-13 and no longer in OneMap).
STATION_CODES = [
    c for c in (
        codes("NS", 1, 28) + codes("EW", 1, 33) + codes("CG", 1, 2) + codes("NE", 1, 18)
        + codes("CC", 1, 32) + codes("DT", 1, 35) + codes("TE", 1, 29) + codes("BP", 1, 13)
        + codes("SE", 1, 5) + codes("SW", 1, 8) + codes("PE", 1, 7) + codes("PW", 1, 7)
    )
    if c not in {"NS6", "NE2", "CC18", "TE10", "TE21"}  # NS6 and NE2 don't exist
]

# Stations not listed here opened before the data starts (2017-01).
OPENED = {
    code: date
    for date, group in {
        "2017-03-31": ["PW4"],
        "2017-06-18": codes("EW", 30, 33),
        "2017-10-21": codes("DT", 20, 35),
        "2019-11-02": ["NS12"],
        "2020-01-31": codes("TE", 1, 3),
        "2021-08-28": codes("TE", 4, 9),
        "2022-11-13": codes("TE", 11, 20) + ["TE22"],
        "2024-06-23": codes("TE", 23, 29),
        "2024-08-15": ["PW2"],
        "2024-12-10": ["NE18"],
        "2025-02-28": ["DT4"],
        "2026-07-12": codes("CC", 30, 32),
    }.items()
    for code in group
}

# Stations whose coded entry is missing from OneMap's search results, looked up by name instead.
STATION_NAMES = {
    "NS1": "JURONG EAST MRT STATION",
    "EW24": "JURONG EAST MRT STATION",
    "EW30": "GUL CIRCLE MRT STATION",
}

ABBREVIATIONS = {
    "AVE": "AVENUE", "BT": "BUKIT", "C'WEALTH": "COMMONWEALTH", "CL": "CLOSE", "CRES": "CRESCENT",
    "CTRL": "CENTRAL", "DR": "DRIVE", "GDNS": "GARDENS", "HTS": "HEIGHTS", "JLN": "JALAN",
    "KG": "KAMPONG", "LOR": "LORONG", "MKT": "MARKET", "NTH": "NORTH", "PK": "PARK", "PL": "PLACE",
    "RD": "ROAD", "ST": "STREET", "ST.": "SAINT", "STH": "SOUTH", "TER": "TERRACE", "TG": "TANJONG",
    "UPP": "UPPER",
}


# --- OneMap -----------------------------------------------------------------------------------------

def read_token(path=ROOT / ".env"):
    for line in path.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "ONEMAP_TOKEN":
            return value.strip().strip("\"'")
    raise RuntimeError(f"ONEMAP_TOKEN not found in {path}")


class OneMap:
    """Throttled OneMap search. Raises on failure, so an error is never mistaken for 'no results'."""

    def __init__(self, token):
        self.session = requests.Session()
        self.session.headers["Authorization"] = token
        self.next_call = 0.0

    def search(self, text, page=1):
        params = {"searchVal": text, "returnGeom": "Y", "getAddrDetails": "Y", "pageNum": page}
        for attempt in range(8):
            time.sleep(max(0.0, self.next_call - time.monotonic()))
            self.next_call = time.monotonic() + SECONDS_PER_REQUEST
            try:
                response = self.session.get(SEARCH_URL, params=params, timeout=20)
            except (requests.ConnectionError, requests.Timeout) as error:
                problem = type(error).__name__
            else:
                if response.status_code in (401, 403):
                    raise RuntimeError(f"OneMap rejected the token ({response.status_code}). Renew it in .env.")
                if response.status_code != 429 and response.status_code < 500:
                    response.raise_for_status()
                    return response.json()
                problem = response.status_code
            time.sleep(min(2 ** attempt, 60))
        raise RuntimeError(f"OneMap search failed for {text!r}: {problem}")

    def search_all(self, text, max_pages=None):
        page = pages = 1
        while page <= pages:
            data = self.search(text, page)
            pages = min(data["totalNumPages"], max_pages or data["totalNumPages"])
            yield from data["results"]
            page += 1


# --- Addresses --------------------------------------------------------------------------------------

def expand_road(name):
    """'ST. GEORGE'S RD' -> 'SAINT GEORGES ROAD', so HDB and OneMap spellings compare equal."""
    words = name.upper().split()
    if words and words[0] == "ST":
        words[0] = "SAINT"
    return " ".join(ABBREVIATIONS.get(w, w) for w in words).replace("'", "").replace(".", "")


def find_address(api, block, street):
    """(lat, lon) of the result whose block and road both match, or None."""
    road = expand_road(street)
    for query in dict.fromkeys([f"{block} {street}", f"{block} {road}"]):
        for r in api.search_all(query, max_pages=3):
            if r["BLK_NO"].upper() == block.upper() and expand_road(r["ROAD_NAME"]) == road:
                return float(r["LATITUDE"]), float(r["LONGITUDE"])
    return None


def geocode_addresses(api, addresses, path=ADDRESS_CSV):
    """Geocode (block, street_name, town) rows into the cache at `path`, skipping those already there."""
    if not path.exists():
        path.write_text("block,street_name,town,lat,lon,source\n")
    cached = pd.read_csv(path, dtype={"block": str})
    done = set(cached[ADDRESS_KEY].itertuples(index=False, name=None))
    todo = [a for a in addresses.itertuples(index=False) if (a.block, a.street_name) not in done]
    with path.open("a", buffering=1) as f:
        for i, a in enumerate(todo, 1):
            found = find_address(api, a.block, a.street_name)
            lat, lon, source = (*found, "onemap") if found else ("", "", "not_found")
            f.write(f"{a.block},{a.street_name},{a.town},{lat},{lon},{source}\n")
            if i % 250 == 0:
                print(f"{i}/{len(todo)} addresses", flush=True)


def fill_missing_addresses(path=ADDRESS_CSV):
    """Approximate addresses OneMap doesn't have by the median of matched blocks on the same street and town."""
    coords = pd.read_csv(path, dtype={"block": str})
    missing = coords["lat"].isna()
    matched = coords[coords["source"] == "onemap"]
    street = matched.groupby(["street_name", "town"])[["lat", "lon"]].median()
    filled = coords.loc[missing, ["street_name", "town"]].join(street, on=["street_name", "town"])
    coords.loc[missing, ["lat", "lon"]] = filled[["lat", "lon"]]
    coords.loc[missing & coords["lat"].notna(), "source"] = "street_median"
    coords.to_csv(path, index=False)
    return coords


# --- Stations ---------------------------------------------------------------------------------------

def build_stations(api, path=STATION_CSV):
    """One row per station code: name, coordinates, and opening date (blank if before 2017)."""
    rows = {}
    for query in ("MRT STATION", "LRT STATION"):
        for r in api.search_all(query):
            match = re.fullmatch(r"(.+ [ML]RT STATION) \((.+)\)", r["BUILDING"])
            for code in re.split(r"\s*/\s*", match[2]) if match else []:
                rows.setdefault(code, (match[1], float(r["LATITUDE"]), float(r["LONGITUDE"])))
    for code, name in STATION_NAMES.items():
        if code not in rows:
            hits = [r for r in api.search_all(name) if re.match(rf"{re.escape(name)}($| \(| EXIT)", r["BUILDING"])]
            if hits:
                rows[code] = (name, np.mean([float(r["LATITUDE"]) for r in hits]),
                              np.mean([float(r["LONGITUDE"]) for r in hits]))
    missing = [c for c in STATION_CODES if c not in rows]
    if missing:
        raise RuntimeError(f"No OneMap location for station codes: {missing}")
    stations = pd.DataFrame([(c, *rows[c]) for c in STATION_CODES], columns=["code", "name", "lat", "lon"])
    stations["opened"] = stations["code"].map(OPENED)
    stations.to_csv(path, index=False)
    return stations


# --- Feature ----------------------------------------------------------------------------------------

def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def add_mrt_distance(df, address_csv=ADDRESS_CSV, station_csv=STATION_CSV):
    """Return a copy of `df` with `dist_mrt_m`: metres to the nearest station open in the month of sale.

    Sales are dated by month only, so a station counts from the month it opens.
    """
    coords = pd.read_csv(address_csv, dtype={"block": str})
    stations = pd.read_csv(station_csv)
    opened = stations["opened"].fillna("0000-00").str[:7].to_numpy()
    distance = haversine_m(coords["lat"].to_numpy()[:, None], coords["lon"].to_numpy()[:, None],
                           stations["lat"].to_numpy(), stations["lon"].to_numpy())

    row = pd.MultiIndex.from_frame(coords[ADDRESS_KEY]).get_indexer(pd.MultiIndex.from_frame(df[ADDRESS_KEY]))
    if (row < 0).any():
        raise ValueError(f"{(row < 0).sum()} sales have no cached address. Run: python mrt_distance.py")

    nearest = np.empty(len(df))
    months = df["month"].to_numpy()
    for month in np.unique(months):
        sold = months == month
        in_service = opened <= month
        nearest[sold] = distance[:, in_service].min(axis=1)[row[sold]]
    return df.assign(dist_mrt_m=nearest)


def main():
    api = OneMap(read_token())
    if not STATION_CSV.exists():
        build_stations(api)
    sales = pd.read_csv(SALES_CSV, usecols=["town", *ADDRESS_KEY], dtype=str)
    geocode_addresses(api, sales.drop_duplicates(ADDRESS_KEY))
    coords = fill_missing_addresses()
    print(coords["source"].value_counts().to_string())
    print(coords[coords["lat"].isna()].to_string())


if __name__ == "__main__":
    main()
