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
EXPECTED_COLUMNS = (
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed", "y",
)


def load_bank_marketing(project_dir):
    csv_path = project_dir / "data" / "raw" / "bank-additional-full.csv"
    if csv_path.is_file():
        source = csv_path
    else:
        with urlopen(UCI_ARCHIVE, timeout=30) as response:
            archive_bytes = response.read()
        with ZipFile(BytesIO(archive_bytes)) as archive:
            source = BytesIO(archive.read("bank-additional/bank-additional-full.csv"))

    data = pd.read_csv(source, sep=";")
    if tuple(data.columns) != EXPECTED_COLUMNS or len(data) != 41_188:
        raise ValueError("Ожидается исходный bank-additional-full.csv с 41 188 строками и 21 столбцом.")
    if data["y"].value_counts(dropna=False).to_dict() != {"no": 36_548, "yes": 4_640}:
        raise ValueError("Количество меток в y отличается от исходного bank-additional-full.csv.")
    return data
