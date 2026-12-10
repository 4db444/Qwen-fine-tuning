from pathlib import PosixPath

from pandas import DataFrame

from ..data.save_data import save_data


def _build_history (trainer) -> DataFrame:
    log_history = trainer.state.log_history
    rows = []
    for entry in log_history:
        row = {}
        if "loss" in entry:
            row["step"] = entry.get("step")
            row["epoch"] = entry.get("epoch")
            row["train_loss"] = entry.get("loss")
        if "eval_loss" in entry:
            row["step"] = entry.get("step")
            row["epoch"] = entry.get("epoch")
            row["eval_loss"] = entry.get("eval_loss")
        if row:
            rows.append(row)
    df = DataFrame(rows)
    if not df.empty:
        df = df.groupby(["step", "epoch"], as_index=False).first()
    return df


def save_training_history (trainer, path : PosixPath, name : str) -> DataFrame:
    history = _build_history(trainer)
    save_data(history, path, name)
    print("Training history saved:")
    print(history.tail().to_string(index=False))
    return history


def evaluate_model (trainer) -> dict:
    metrics = trainer.evaluate()
    print("Evaluation metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    return metrics
