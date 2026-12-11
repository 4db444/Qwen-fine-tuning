from datasets import load_dataset

from src.config import DATASET_NAME, DATASET_SPLIT, RAW_DATA_FILE, RAW_DATA_PATH
from src.utils import ensure_dir


def main () -> None:
    ensure_dir(RAW_DATA_PATH)
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    df = dataset.to_pandas()
    df.to_csv(RAW_DATA_PATH / RAW_DATA_FILE, index=False)
    print(f"Saved raw dataset to {RAW_DATA_PATH / RAW_DATA_FILE}")


if __name__ == "__main__":
    main()
