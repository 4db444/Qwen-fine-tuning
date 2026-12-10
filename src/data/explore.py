from pathlib import PosixPath

from datasets import Dataset
from pandas import DataFrame, Series

from ..visualization.bar_plot import create_bar_plot
from .save_data import save_data


def _get_basic_info (dataset : Dataset) -> DataFrame:
    info = {
        "num_rows" : [dataset.num_rows],
        "num_columns" : [len(dataset.column_names)],
        "columns" : [", ".join(dataset.column_names)],
    }
    return DataFrame(info)


def _get_missing_values (df : DataFrame) -> DataFrame:
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    report = DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    return report


def _get_duplicates (df : DataFrame, subset : list[str]) -> DataFrame:
    duplicate_count = int(df.duplicated(subset=subset).sum())
    return DataFrame({"duplicate_rows": [duplicate_count], "subset": [", ".join(subset)]})


def _get_category_distribution (df : DataFrame, column : str) -> DataFrame:
    distribution = df[column].value_counts().reset_index()
    distribution.columns = [column, "count"]
    return distribution


def _get_text_length_stats (df : DataFrame, columns : list[str]) -> DataFrame:
    stats = {}
    for col in columns:
        lengths = df[col].astype(str).str.split().str.len()
        stats[col] = {
            "min_words" : int(lengths.min()),
            "max_words" : int(lengths.max()),
            "mean_words" : round(float(lengths.mean()), 2),
            "median_words" : float(lengths.median()),
        }
    return DataFrame(stats)


def _get_sample_rows (df : DataFrame, n : int = 5) -> DataFrame:
    return df.head(n)


def full_analyse (dataset : Dataset, save_path : PosixPath, text_columns : list[str], category_column : str, intent_column : str) -> dict[str, DataFrame]:
    df = dataset.to_pandas()

    basic_info = _get_basic_info(dataset)
    missing_values = _get_missing_values(df)
    duplicates = _get_duplicates(df, text_columns)
    category_distribution = _get_category_distribution(df, category_column)
    intent_distribution = _get_category_distribution(df, intent_column)
    text_length_stats = _get_text_length_stats(df, text_columns)
    sample_rows = _get_sample_rows(df)

    save_data(basic_info, save_path, "basic_info")
    save_data(missing_values, save_path, "missing_values", index=True)
    save_data(duplicates, save_path, "duplicates")
    save_data(category_distribution, save_path, "category_distribution")
    save_data(intent_distribution, save_path, "intent_distribution")
    save_data(text_length_stats, save_path, "text_length_stats", index=True)
    save_data(sample_rows, save_path, "sample_rows")

    print("Basic info:")
    print(basic_info.to_string(index=False))
    print("Missing values:")
    print(missing_values.to_string())
    print("Duplicates:")
    print(duplicates.to_string(index=False))

    return {
        "basic_info" : basic_info,
        "missing_values" : missing_values,
        "duplicates" : duplicates,
        "category_distribution" : category_distribution,
        "intent_distribution" : intent_distribution,
        "text_length_stats" : text_length_stats,
        "sample_rows" : sample_rows,
    }
