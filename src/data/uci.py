from pathlib import Path
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
import pandas as pd

ARCHIVES = {
    "german": "144/statlog+german+credit+data.zip",
    "taiwan": "350/default+of+credit+card+clients.zip",
}


def public(name, cache=None):
    path = Path(cache) / f"{name}.zip" if cache else None
    if path and path.exists():
        archive = ZipFile(path)
    else:
        with urlopen(
            "https://archive.ics.uci.edu/static/public/" + ARCHIVES[name], timeout=60
        ) as response:
            payload = response.read()
        archive = ZipFile(BytesIO(payload))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
    with archive:
        if name == "german":
            frame = pd.read_csv(archive.open("german.data"), sep=r"\s+", header=None)
            frame.columns = [f"A{i}" for i in range(1, 22)]
            frame["default"] = frame.pop("A21") - 1
        else:
            frame = pd.read_excel(
                BytesIO(archive.read("default of credit card clients.xls")), header=1
            ).drop(columns="ID")
            frame.rename(columns={frame.columns[-1]: "default"}, inplace=True)
    if not set(frame.default.unique()) == {0, 1}:
        raise ValueError("Unexpected UCI labels")
    return frame
