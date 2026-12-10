from pathlib import PosixPath

from datasets import Dataset, DatasetDict
from pandas import DataFrame


def save_data (df : DataFrame, path : PosixPath, name : str, index : bool = False) -> None:
    df.to_csv(path / f"{name}.csv", index=index)


def save_dataset (dataset : Dataset | DatasetDict, path : PosixPath, name : str) -> None:
    dataset.save_to_disk(str(path / name))
