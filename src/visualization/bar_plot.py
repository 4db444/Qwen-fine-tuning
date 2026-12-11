from pathlib import PosixPath

from pandas import DataFrame
from matplotlib import pyplot
from seaborn import barplot

from ..utils import ensure_dir


def create_bar_plot (df : DataFrame, x_col : str, y_col : str, title : str, path : PosixPath, name : str, top_n : int | None = None) -> None:
    ensure_dir(path)
    plot_df = df.copy()
    if top_n is not None:
        plot_df = plot_df.head(top_n)
    pyplot.figure(figsize=(12, 6))
    barplot(data=plot_df, x=x_col, y=y_col)
    pyplot.title(title)
    pyplot.xticks(rotation=45, ha="right")
    pyplot.tight_layout()
    pyplot.savefig(path / f"{name}.png")
    pyplot.close()
