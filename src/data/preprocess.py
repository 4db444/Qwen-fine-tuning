import re

from datasets import Dataset
from pandas import DataFrame


def _normalize_text (text : str) -> str:
    text = str(text)
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def _normalize_columns (df : DataFrame, columns : list[str]) -> DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = df[col].apply(_normalize_text)
    return df


def _drop_missing (df : DataFrame, columns : list[str]) -> DataFrame:
    df = df.dropna(subset=columns)
    return df


def _drop_empty (df : DataFrame, columns : list[str]) -> DataFrame:
    for col in columns:
        if col in df.columns:
            df = df[df[col].astype(str).str.strip() != ""]
    return df


def _drop_duplicates (df : DataFrame, columns : list[str]) -> DataFrame:
    df = df.drop_duplicates(subset=columns)
    return df


def clean_dataframe (df : DataFrame, text_columns : list[str]) -> DataFrame:
    df = df.copy()
    df = _normalize_columns(df, text_columns)
    df = _drop_missing(df, text_columns)
    df = _drop_empty(df, text_columns)
    df = _drop_duplicates(df, text_columns)
    df = df.reset_index(drop=True)
    return df


def clean_dataset (dataset : Dataset, text_columns : list[str]) -> Dataset:
    df = dataset.to_pandas()
    df = clean_dataframe(df, text_columns)
    cleaned = Dataset.from_pandas(df, preserve_index=False)
    return cleaned
