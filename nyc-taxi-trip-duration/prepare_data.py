"""Download and check the NYC taxi data used by nyc_taxi_trip_duration.ipynb.

    python prepare_data.py                  download anything missing into data/, then check it
    python prepare_data.py --check          check files you already have, download nothing
    python prepare_data.py --standardise    also write tidy copies to data_standardised/

The notebook reads the original files in data/ directly, so the standardised copies are optional.
They give every month the same column names and types, for use in other tools or projects.
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

import duckdb

BASE = "https://d37ci6vzurychx.cloudfront.net"
ZONES = "taxi_zone_lookup.csv"

# Rows per month in the files used for the published results (downloaded December 2026).
# The TLC sometimes revises old files, so a difference is reported but is not an error.
ROWS = {
    "2023-01": 3_066_766, "2023-02": 2_913_955, "2023-03": 3_403_766, "2023-04": 3_288_250,
    "2023-05": 3_513_649, "2023-06": 3_307_234, "2023-07": 2_907_108, "2023-08": 2_824_209,
    "2023-09": 2_846_722, "2023-10": 3_522_285, "2023-11": 3_339_715, "2023-12": 3_376_567,
    "2024-01": 2_964_624, "2024-02": 3_007_526, "2024-03": 3_582_628, "2024-04": 3_514_289,
    "2024-05": 3_723_833, "2024-06": 3_539_193, "2024-07": 3_076_903, "2024-08": 2_979_183,
    "2024-09": 3_633_030, "2024-10": 3_833_771, "2024-11": 3_646_369, "2024-12": 3_668_371,
    "2025-01": 3_475_226, "2025-02": 3_577_543, "2025-03": 4_145_257,
}

# Columns the notebook needs: standard name -> type.
COLUMNS = {
    "VendorID": "INTEGER", "tpep_pickup_datetime": "TIMESTAMP", "tpep_dropoff_datetime": "TIMESTAMP",
    "passenger_count": "INTEGER", "trip_distance": "DOUBLE", "RatecodeID": "INTEGER", "PULocationID": "INTEGER",
    "DOLocationID": "INTEGER", "payment_type": "INTEGER", "fare_amount": "DOUBLE", "cbd_congestion_fee": "DOUBLE",
}
OPTIONAL = {"cbd_congestion_fee"}  # only collected from January 2025


def name(month: str) -> str:
    return f"yellow_tripdata_{month}.parquet"


def sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def download(url: str, dest: Path, tries: int = 3) -> None:
    """Fetch one file. A partial download is never left behind under the final name."""
    if dest.exists() and dest.stat().st_size > 0:
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, tries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as out:
                expected = int(response.headers.get("Content-Length") or 0)
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            if expected and part.stat().st_size != expected:
                raise OSError(f"incomplete: {part.stat().st_size} of {expected} bytes")
            part.replace(dest)
            print(f"  downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except OSError as error:
            print(f"  attempt {attempt} of {tries} failed for {dest.name}: {error}")
            part.unlink(missing_ok=True)
            if attempt < tries:
                time.sleep(5 * attempt)
    sys.exit(f"Could not download {url}\nDownload it in a browser and save it in {dest.parent}, then run this again.")


def columns_of(con, path: Path) -> dict:
    """Map lower-case column names to the names used in this file."""
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{sql_path(path)}')").fetchall()
    return {row[0].lower(): row[0] for row in rows}


def check(con, data: Path) -> bool:
    """Confirm every file is present, readable and has the columns the notebook needs."""
    problems, notes, total = [], [], 0
    if not (data / ZONES).exists():
        problems.append(f"{ZONES}: missing")
    else:
        zones = con.execute(f"SELECT count(DISTINCT LocationID) FROM read_csv('{sql_path(data / ZONES)}', header=true)").fetchone()[0]
        if zones < 263:
            problems.append(f"{ZONES}: expected at least 263 zones, found {zones}")
    for month, expected in ROWS.items():
        path = data / name(month)
        if not path.exists():
            problems.append(f"{path.name}: missing")
            continue
        try:
            found = columns_of(con, path)
            rows = con.execute(f"SELECT count(*) FROM read_parquet('{sql_path(path)}')").fetchone()[0]
        except duckdb.Error as error:
            problems.append(f"{path.name}: cannot be read, delete it and run again ({str(error).splitlines()[0]})")
            continue
        lost = [c for c in COLUMNS if c.lower() not in found and c not in OPTIONAL]
        if lost:
            problems.append(f"{path.name}: columns missing: {', '.join(lost)}")
        if rows != expected:
            notes.append(f"{path.name}: {rows:,} rows, was {expected:,} for the published results")
        total += rows
    print(f"  {len(ROWS)} months expected, {total:,} trips found")
    for note in notes:
        print("  note:", note)
    for problem in problems:
        print("  PROBLEM:", problem)
    return not problems


def standardise(con, data: Path, out: Path) -> None:
    """Write one tidy PARQUET file per month. No rows are removed: cleaning happens in the notebook."""
    out.mkdir(parents=True, exist_ok=True)
    for month in ROWS:
        source, dest = data / name(month), out / name(month)
        found = columns_of(con, source)
        select = ", ".join(
            f'CAST({chr(34) + found[c.lower()] + chr(34) if c.lower() in found else "NULL"} AS {t}) AS {c}' for c, t in COLUMNS.items()
        )
        part = dest.with_suffix(".part")
        con.execute(f"COPY (SELECT {select} FROM read_parquet('{sql_path(source)}')) TO '{sql_path(part)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        part.replace(dest)
        print(f"  wrote {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="check existing files without downloading")
    parser.add_argument("--standardise", action="store_true", help="also write copies with consistent names and types")
    parser.add_argument("--data-dir", type=Path, default=here / "data", help="where the original files are kept")
    parser.add_argument("--out-dir", type=Path, default=here / "data_standardised", help="where standardised copies go")
    args = parser.parse_args()
    if args.standardise and args.out_dir.resolve() == args.data_dir.resolve():
        parser.error("--out-dir must differ from --data-dir, or the original files would be overwritten")

    if not args.check:
        print("Downloading missing files (about 1.5 GB in total)")
        args.data_dir.mkdir(parents=True, exist_ok=True)
        download(f"{BASE}/misc/{ZONES}", args.data_dir / ZONES)
        for month in ROWS:
            download(f"{BASE}/trip-data/{name(month)}", args.data_dir / name(month))

    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    print("Checking files")
    if not check(con, args.data_dir):
        sys.exit("Some files need attention, see above.")
    if args.standardise:
        print("Writing standardised copies")
        standardise(con, args.data_dir, args.out_dir)
    print("Ready. Open nyc_taxi_trip_duration.ipynb and run all cells.")


if __name__ == "__main__":
    main()
