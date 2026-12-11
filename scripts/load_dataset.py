from datasets import load_dataset

from src.config import DATASET_NAME, DATASET_SPLIT, RAW_DATA_FILE, RAW_DATA_PATH


def main () -> None:
    RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    df = dataset.to_pandas()
    df.to_csv(RAW_DATA_PATH / RAW_DATA_FILE, index=False)
    print(f"Saved raw dataset to {RAW_DATA_PATH / RAW_DATA_FILE}")


if __name__ == "__main__":
    main()
