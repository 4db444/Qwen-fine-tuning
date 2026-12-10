from pathlib import PosixPath

from trl import SFTConfig, SFTTrainer


def _build_training_args (output_dir : PosixPath, epochs : int, batch_size : int, gradient_accumulation_steps : int, learning_rate : float, weight_decay : float, warmup_ratio : float, logging_steps : int, save_strategy : str, evaluation_strategy : str, seed : int, max_steps : int = -1) -> SFTConfig:
    args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        save_strategy=save_strategy,
        eval_strategy=evaluation_strategy,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=seed,
        max_steps=max_steps,
        fp16=False,
        remove_unused_columns=False,
        dataset_text_field="text",
        max_length=512,
    )
    return args


def train_model (model, tokenizer, train_dataset, eval_dataset, output_dir : PosixPath, epochs : int, batch_size : int, gradient_accumulation_steps : int, learning_rate : float, weight_decay : float, warmup_ratio : float, logging_steps : int, save_strategy : str, evaluation_strategy : str, seed : int, max_steps : int = -1) -> SFTTrainer:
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
        max_steps=max_steps,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    return trainer
