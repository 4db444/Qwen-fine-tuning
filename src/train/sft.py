from inspect import signature
from pathlib import PosixPath

from transformers import EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer


def _build_training_args (output_dir : PosixPath, epochs : int, batch_size : int, gradient_accumulation_steps : int, learning_rate : float, weight_decay : float, warmup_ratio : float, logging_steps : int, save_strategy : str, evaluation_strategy : str, seed : int, max_length : int, max_steps : int = -1) -> SFTConfig:
    params = signature(SFTConfig.__init__).parameters
    kwargs = {
        "output_dir" : str(output_dir),
        "num_train_epochs" : epochs,
        "per_device_train_batch_size" : batch_size,
        "per_device_eval_batch_size" : batch_size,
        "gradient_accumulation_steps" : gradient_accumulation_steps,
        "learning_rate" : learning_rate,
        "weight_decay" : weight_decay,
        "warmup_ratio" : warmup_ratio,
        "logging_steps" : logging_steps,
        "save_strategy" : save_strategy,
        "load_best_model_at_end" : True,
        "metric_for_best_model" : "eval_loss",
        "greater_is_better" : False,
        "report_to" : "none",
        "seed" : seed,
        "max_steps" : max_steps,
        "fp16" : False,
        "remove_unused_columns" : False,
    }

    if "eval_strategy" in params:
        kwargs["eval_strategy"] = evaluation_strategy
    else:
        kwargs["evaluation_strategy"] = evaluation_strategy

    if "max_length" in params:
        kwargs["max_length"] = max_length
    elif "max_seq_length" in params:
        kwargs["max_seq_length"] = max_length

    if "dataset_text_field" in params:
        kwargs["dataset_text_field"] = "text"

    filtered = {key: value for key, value in kwargs.items() if key in params}
    args = SFTConfig(**filtered)
    return args


def train_model (model, tokenizer, train_dataset, eval_dataset, output_dir : PosixPath, epochs : int, batch_size : int, gradient_accumulation_steps : int, learning_rate : float, weight_decay : float, warmup_ratio : float, logging_steps : int, save_strategy : str, evaluation_strategy : str, seed : int, max_length : int = 512, early_stopping_patience : int | None = None, max_steps : int = -1) -> SFTTrainer:
    training_args = _build_training_args(
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        save_strategy=save_strategy,
        evaluation_strategy=evaluation_strategy,
        seed=seed,
        max_length=max_length,
        max_steps=max_steps,
    )
    trainer_params = signature(SFTTrainer.__init__).parameters
    kwargs = {
        "model" : model,
        "args" : training_args,
        "train_dataset" : train_dataset,
        "eval_dataset" : eval_dataset,
    }

    if "processing_class" in trainer_params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        kwargs["tokenizer"] = tokenizer

    if "dataset_text_field" in trainer_params:
        kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params:
        kwargs["max_seq_length"] = max_length

    if early_stopping_patience is not None and "callbacks" in trainer_params:
        kwargs["callbacks"] = [EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)]

    trainer = SFTTrainer(**kwargs)
    trainer.train()
    return trainer
