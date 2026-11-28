"""Build a wide daily-return CSV from the December 2024 French archive or WRDS."""
import argparse
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import pandas as pd
import requests

ARCHIVE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/"
INDUSTRIES = ("10_Industry_Portfolios_daily_CSV.zip", "e2c3cb591feb794a2d22930dab5f487ea5f5c51ede7dd7a5703ada022ae8b36a")
FACTORS = ("F-F_Research_Data_Factors_daily_CSV.zip", "2ea687afb4b1b8f75c67bcb8b414a6bc5510e42d36b8671335b0fced2ae3b985")
START = "2019-01-01"
END = "2024-12-31"


def archived_table(spec, cache, marker):
    name, digest = spec
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if path.exists():
        payload = path.read_bytes()
    else:
        response = requests.get(ARCHIVE + name, timeout=60)
        response.raise_for_status()
        payload = response.content
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Archive checksum mismatch for {name}. Check the source and cached file.")
    if not path.exists():
        with NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp.write(payload)
        Path(temp.name).replace(path)
    with ZipFile(BytesIO(payload)) as archive:
        lines = archive.read(archive.namelist()[0]).decode("latin1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == marker)
    header = start if marker.startswith(",") else start + 1
    end = next((i for i in range(header + 1, len(lines)) if not lines[i].strip()), len(lines))
    frame = pd.read_csv(StringIO("\n".join(lines[header:end])), index_col=0, na_values=[-99.99, -999])
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m%d").rename("date")
    frame.columns = frame.columns.str.strip()
    return frame.loc[START:END] / 100


def wrds_returns(permnos, calendar):
    import wrds

    ids = tuple(dict.fromkeys(permnos))
    if len(ids) < 2:
        raise ValueError("Supply at least two distinct historical PERMNOs.")
    sql = """
        SELECT permno, dlycaldt AS date, dlyret AS ret
        FROM crsp.dsf_v2
        WHERE permno IN %(ids)s AND dlycaldt BETWEEN %(start)s AND %(end)s
    """
    connection = wrds.Connection()
    try:
        rows = connection.raw_sql(sql, params={"ids": ids, "start": START, "end": END}, date_cols=["date"])
    finally:
        connection.close()
    panel = rows.pivot(index="date", columns="permno", values="ret")
    return panel.reindex(index=calendar, columns=ids).astype(float)


def prepare(output, permnos=None):
    cache = output.parent / "archive"
    rf = archived_table(FACTORS, cache, ",Mkt-RF,SMB,HML,RF")["RF"].rename("rf")
    if permnos is None:
        assets = archived_table(INDUSTRIES, cache, "Average Value Weighted Returns -- Daily")
        if not assets.index.equals(rf.index):
            raise ValueError("Industry and risk-free trading calendars differ.")
    else:
        assets = wrds_returns(permnos, rf.index)
    frame = pd.concat([rf, assets], axis=1)
    if frame.isna().any().any():
        missing = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Missing returns for {missing}. This fixed-universe backtest needs a complete panel.")
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as temp:
        frame.to_csv(temp, float_format="%.10g")
    Path(temp.name).replace(output)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--permnos", type=int, nargs="+", help="Use authorized WRDS stock data for these historical PERMNOs")
    args = parser.parse_args()
    output = args.output or Path("data/wrds.csv" if args.permnos else "data/industries.csv")
    data = prepare(output, args.permnos)
    print(f"Wrote {len(data)} sessions and {len(data.columns)-1} assets to {output}")
