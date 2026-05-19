from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainerArgs:
    train_sets: Optional[str] = None
    val_sets: Optional[str] = None
    test_sets: Optional[str] = None
    taxa_embed_file: Optional[str] = None

    output_home: Optional[str] = None
    model_home: Optional[str] = None
    reuse_home: Optional[str] = None

    batch_size: int = 1
    mixed_precision: str = 'bf16'
    gradient_accumulation_steps: int = 1
    seed: int = 42
    save_every_steps: int = 1
    eval_every_steps: int = 1
    log_every_steps: int = 5
    lr: float = 3e-5
    num_epochs: int = 1
    steps_per_epoch: Optional[int] = None
    warmup_rate: float = 0.1
    max_grad_norm: float = 1.0

    num_workers: int = 1
    pin_memory: bool = True
    split_batches: bool = False
    deepspeed_config: Optional[str] = None

    keep_last_ckpts: int = 3
    project_name: str = 'pretrain'
    api_key: Optional[str] = None
