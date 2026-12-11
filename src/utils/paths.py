from pathlib import PosixPath


def ensure_dir (path : PosixPath) -> PosixPath:
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
    return path
