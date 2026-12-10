from datasets import Dataset, DatasetDict, load_dataset


def load_data (dataset_name : str, split : str = "train") -> Dataset:
    dataset = load_dataset(dataset_name, split=split)
    return dataset


def load_data_dict (dataset_name : str) -> DatasetDict:
    dataset = load_dataset(dataset_name)
    return dataset
