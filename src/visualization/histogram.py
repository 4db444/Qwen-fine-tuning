from pathlib import PosixPath

from pandas import Series
from matplotlib import pyplot
from seaborn import histplot

from ..utils import ensure_dir


def create_histogram (values : Series, title : str, x_label : str, path : PosixPath, name : str) -> None:
    ensure_dir(path)
    pyplot.figure(figsize=(10, 5))
    histplot(values, kde=True)
    pyplot.title(title)
    pyplot.xlabel(x_label)
    pyplot.tight_layout()
    pyplot.savefig(path / f"{name}.png")
    pyplot.close()
