from peft import LoraConfig, TaskType, get_peft_model


def _build_lora_config (rank : int, alpha : int, dropout : float, target_modules : list[str], bias : str) -> LoraConfig:
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias=bias,
        task_type=TaskType.CAUSAL_LM,
    )
    return config


def apply_lora (model, rank : int, alpha : int, dropout : float, target_modules : list[str], bias : str):
    config = _build_lora_config(rank, alpha, dropout, target_modules, bias)
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model
