from datasets import Dataset, DatasetDict


def _tokenize_example (example : dict, tokenizer, max_length : int) -> dict:
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    return tokenized


def tokenize_dataset (dataset : Dataset, tokenizer, max_length : int) -> Dataset:
    tokenized = dataset.map(
        lambda example: _tokenize_example(example, tokenizer, max_length),
        remove_columns=dataset.column_names,
    )
    return tokenized


def tokenize_dataset_dict (dataset_dict : DatasetDict, tokenizer, max_length : int) -> DatasetDict:
    tokenized = DatasetDict()
    for split_name, split_dataset in dataset_dict.items():
        tokenized[split_name] = tokenize_dataset(split_dataset, tokenizer, max_length)
    return tokenized


def get_token_length_stats (dataset : Dataset, tokenizer, max_length : int) -> dict[str, float]:
    lengths = []
    for example in dataset:
        tokens = tokenizer(example["text"], truncation=False, padding=False)
        lengths.append(len(tokens["input_ids"]))
    stats = {
        "min_tokens" : float(min(lengths)),
        "max_tokens" : float(max(lengths)),
        "mean_tokens" : float(sum(lengths) / len(lengths)),
        "over_max_length" : float(sum(1 for l in lengths if l > max_length)),
    }
    return stats
