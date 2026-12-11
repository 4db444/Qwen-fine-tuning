from datasets import Dataset, DatasetDict, load_dataset

from ..config import DATASET_NAME, DATASET_SPLIT


def load_data (dataset_name : str = DATASET_NAME, split : str = DATASET_SPLIT) -> Dataset:
    dataset = load_dataset(dataset_name, split=split)
    return dataset


def load_data_dict (dataset_name : str = DATASET_NAME) -> DatasetDict:
    dataset = load_dataset(dataset_name)
    return dataset
