from pathlib import PosixPath

from pandas import DataFrame, Series
from matplotlib import pyplot
from seaborn import histplot


def create_histogram (values : Series, title : str, x_label : str, path : PosixPath, name : str) -> None:
    pyplot.figure(figsize=(10, 5))
    histplot(values, kde=True)
    pyplot.title(title)
    pyplot.xlabel(x_label)
    pyplot.tight_layout()
    pyplot.savefig(path / f"{name}.png")
    pyplot.close()
