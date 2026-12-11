from pathlib import PosixPath

from datasets import Dataset, DatasetDict
from pandas import DataFrame

from ..utils import ensure_dir


def save_data (df : DataFrame, path : PosixPath, name : str, index : bool = False) -> None:
    ensure_dir(path)
    df.to_csv(path / f"{name}.csv", index=index)


def save_dataset (dataset : Dataset | DatasetDict, path : PosixPath, name : str) -> None:
    ensure_dir(path)
    dataset.save_to_disk(str(path / name))
