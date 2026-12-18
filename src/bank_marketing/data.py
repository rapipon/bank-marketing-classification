"""Load the canonical Bank Marketing CSV, downloading it from UCI when absent."""

from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd


UCI_ARCHIVE = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
)
TRAIN_FRACTION = 0.8
N_SPLITS = 5
TARGET_ENCODING = {"no": 0, "yes": 1}


def load_bank_marketing(project_dir):
    csv_path = project_dir / "data" / "raw" / "bank-additional-full.csv"
    if csv_path.is_file():
        return pd.read_csv(csv_path, sep=";")

    with urlopen(UCI_ARCHIVE, timeout=30) as response:
        archive_bytes = response.read()
    with ZipFile(BytesIO(archive_bytes)) as archive:
        csv_bytes = archive.read("bank-additional/bank-additional-full.csv")
    return pd.read_csv(BytesIO(csv_bytes), sep=";")
