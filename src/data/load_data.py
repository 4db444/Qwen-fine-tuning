from pathlib import PosixPath

from datasets import Dataset, DatasetDict
from pandas import read_csv

from ..config import RAW_DATA_FILE, RAW_DATA_PATH


def load_data (path : PosixPath = RAW_DATA_PATH / RAW_DATA_FILE) -> Dataset:
    df = read_csv(path)
    dataset = Dataset.from_pandas(df, preserve_index=False)
    return dataset


def load_data_dict (path : PosixPath = RAW_DATA_PATH / RAW_DATA_FILE) -> DatasetDict:
    dataset = load_data(path)
    dataset_dict = DatasetDict({"train": dataset})
    return dataset_dict
