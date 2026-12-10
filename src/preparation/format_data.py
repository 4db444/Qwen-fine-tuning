from datasets import Dataset
from pandas import DataFrame


def _build_messages (instruction : str, response : str) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": "You are a helpful customer support assistant."},
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]
    return messages


def _format_example (example : dict, tokenizer) -> dict:
    messages = _build_messages(example["instruction"], example["response"])
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text, "messages": messages}


def format_dataset (dataset : Dataset, tokenizer) -> Dataset:
    formatted = dataset.map(lambda example: _format_example(example, tokenizer))
    return formatted


def format_dataframe (df : DataFrame, tokenizer) -> list[str]:
    texts = []
    for _, row in df.iterrows():
        messages = _build_messages(str(row["instruction"]), str(row["response"]))
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return texts
