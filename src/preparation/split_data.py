from datasets import Dataset, DatasetDict


def split_dataset (dataset : Dataset, train_ratio : float, validation_ratio : float, test_ratio : float, seed : int) -> DatasetDict:
    test_size = validation_ratio + test_ratio
    train_test = dataset.train_test_split(test_size=test_size, seed=seed)

    relative_test = test_ratio / test_size
    validation_test = train_test["test"].train_test_split(test_size=relative_test, seed=seed)

    dataset_dict = DatasetDict({
        "train": train_test["train"],
        "validation": validation_test["train"],
        "test": validation_test["test"],
    })
    return dataset_dict
