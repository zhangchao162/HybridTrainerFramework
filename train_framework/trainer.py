import os
import math
import torch
import numpy as np
import time

from abc import abstractmethod
from datetime import timedelta
from accelerate import DistributedDataParallelKwargs, InitProcessGroupKwargs, DeepSpeedPlugin, Accelerator
from accelerate.utils import ProjectConfiguration
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, IterableDataset
from transformers import set_seed, get_cosine_schedule_with_warmup

from .trainer_args import TrainerArgs


class GenericTrainer:
    def __init__(self, model, args: TrainerArgs):
        set_seed(args.seed)
        if args.mixed_precision == 'bf16':
            torch.set_default_dtype(torch.bfloat16)
        elif args.mixed_precision == 'fp16':
            torch.set_default_dtype(torch.float16)
        else:
            torch.set_default_dtype(torch.float32)
        self.model = model
        self.model_config = self.model.config
        self.args = args
        self.global_step = 0
        self.callbacks = []

        self.output_home = args.output_home or os.path.join(os.getcwd(), "output")
        self.ckpt_home = os.path.join(self.output_home, "ckpt")

        self.accelerator = self._init_accelerator()
        self.is_main_process = self.accelerator.is_main_process
        self.device = self.accelerator.device

        if self.is_main_process:
            os.makedirs(self.ckpt_home, exist_ok=True)
            self.accelerator.init_trackers(
                project_name=self.args.project_name,
                config={
                    'lr': self.args.lr, 'batch_size': self.args.batch_size,
                    'gradient_accumulation_steps': self.args.gradient_accumulation_steps})
        train_dataset, eval_dataset = self.init_dataset()
        self.is_iterable_dataset = isinstance(train_dataset, IterableDataset)
        self.train_dataloader = self._build_dataloader(train_dataset, shuffle=True)
        self.eval_dataloader = self._build_dataloader(eval_dataset, shuffle=False)

        trainable_params = 0
        for param in self.model.parameters():
            trainable_params += param.numel()
        if self.is_main_process:
            self.accelerator.print(self.model)
            self.accelerator.print(f'Model trainable parameters: {trainable_params}')

        self.optimizer = AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
        prepare_objs = [self.model, self.train_dataloader, self.eval_dataloader, self.optimizer]
        prepare_res = self.accelerator.prepare(*prepare_objs)
        self.model, self.train_dataloader, self.eval_dataloader, self.optimizer = prepare_res

        steps_per_epoch = self.args.steps_per_epoch if self.is_iterable_dataset else len(self.train_dataloader)
        self.total_steps = math.ceil(steps_per_epoch * self.args.num_epochs / self.args.gradient_accumulation_steps)
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(self.args.warmup_rate * self.total_steps),
            num_training_steps=self.total_steps,
        )
        self.accelerator.register_for_checkpointing(self.scheduler)

    def register_callback(self, callback):
        self.callbacks.append(callback)

    def _init_accelerator(self):
        ddp_kwargs = DistributedDataParallelKwargs(
            find_unused_parameters=True, static_graph=False, check_reduction=False
        )
        accelerator_kwargs = {
            "mixed_precision": self.args.mixed_precision,
            "gradient_accumulation_steps": self.args.gradient_accumulation_steps,
            "project_config": ProjectConfiguration(
                project_dir=self.ckpt_home, logging_dir=os.path.join(self.ckpt_home, 'swanlab_logs'),
            ),
            "log_with": "swanlab",
            "kwargs_handlers": [
                ddp_kwargs, InitProcessGroupKwargs(timeout=timedelta(seconds=1800))],
            "split_batches": self.args.split_batches,
        }
        if self.args.deepspeed_config:
            deepspeed_plugin = DeepSpeedPlugin(hf_ds_config=self.args.deepspeed_config)
            accelerator_kwargs.update({'deepspeed_plugin': deepspeed_plugin})
        return Accelerator(**accelerator_kwargs)

    def _build_dataloader(self, dataset, shuffle=True):
        num_workers = getattr(self.args, 'num_workers', 4)
        batch_size = self.args.batch_size
        pin_memory = getattr(self.args, 'pin_memory', True)
        effective_num_workers = num_workers

        if isinstance(dataset, IterableDataset):
            dataloader_shuffle = False
            sampler = None
            drop_last = False
        else:
            dataloader_shuffle = shuffle
            sampler = None
            drop_last = True
        collate_fn = getattr(dataset, "collate_fn", None)
        persistent = effective_num_workers > 0

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=dataloader_shuffle,
            sampler=sampler,
            num_workers=effective_num_workers,
            pin_memory=pin_memory and self.device.type == "cuda",
            drop_last=drop_last,
            collate_fn=collate_fn,
            prefetch_factor=2 if effective_num_workers > 0 else None,
            persistent_workers=persistent,
        )

    def _save_ckpt(self, epoch, global_step, **kwargs):
        try:
            ckpt_dir = os.path.join(self.ckpt_home, f"checkpoint_epoch_{epoch}_step_{global_step}")
            self.accelerator.wait_for_everyone()
            self.accelerator.save_state(ckpt_dir)
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            state_dict = self.accelerator.get_state_dict(self.model)

            if self.accelerator.is_main_process:
                unwrapped_model.config.save_pretrained(ckpt_dir)
                torch.save(state_dict, os.path.join(ckpt_dir, 'pytorch_model.bin'))
                self._clean_old_checkpoints()
            self.accelerator.print(f"Successfully saved checkpoint to {ckpt_dir}")
        except Exception as e:
            self.accelerator.print(f'Failed to save checkpoint: {e}')

    def _clean_old_checkpoints(self):
        if not self.is_main_process:
            return
        import shutil
        import os
        ckpt_list = []
        for it in os.listdir(self.ckpt_home):
            it_pth = os.path.join(self.ckpt_home, it)
            if not os.path.isdir(it_pth) or not it.startswith("checkpoint_epoch_"):
                continue
            ckpt_list.append((it_pth, os.path.getmtime(it_pth)))
        ckpt_list.sort(key=lambda x: x[1], reverse=True)
        keep_num = getattr(self.args, 'keep_last_ckpts', 3)
        if len(ckpt_list) >= keep_num:
            for old_ckpt_path, _ in ckpt_list[keep_num:]:
                shutil.rmtree(old_ckpt_path)

    @abstractmethod
    def init_dataset(self) -> tuple[Dataset | IterableDataset, Dataset | IterableDataset]:
        ...

    @abstractmethod
    def compute_metrics(self, logits, labels, **kwargs):
        ...

    @abstractmethod
    def train_step(self, sample, **kwargs):
        ...

    @abstractmethod
    def eval_step(self, sample, **kwargs):
        ...

    def _log_metrics(self, epoch, metrics):
        current_lr = self.optimizer.param_groups[0]['lr']
        metrics['train/lr'] = current_lr
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        log_str = f"[{current_time}] Epoch {epoch + 1}/{self.args.num_epochs} | Step {self.global_step}/{self.total_steps} | "

        formatted_items = []
        for k, v in metrics.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            if k == 'train/lr' or (isinstance(v, float) and (v < 1e-4 or v > 1e4)):
                formatted_items.append(f"{k}: {v:.4e}")
            elif isinstance(v, float):
                formatted_items.append(f"{k}: {v:.4f}")
            else:
                formatted_items.append(f"{k}: {v}")
        log_str += " | ".join(formatted_items)
        self.accelerator.print(log_str)

        log_freq = getattr(self.args, 'log_every_steps', 5)
        if self.global_step % log_freq == 0:
            self.accelerator.log(metrics, step=self.global_step)

    def _run_training_step(self, epoch, step, sample):
        metrics = {}
        with self.accelerator.accumulate(self.model):
            with self.accelerator.autocast():
                metrics = self.train_step(sample)

            for cb in self.callbacks:
                cb.on_train_step_end(self, epoch, step, metrics)

            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            if self.accelerator.sync_gradients:
                self.global_step += 1
                self.scheduler.step()
                for cb in self.callbacks:
                    cb.on_gradient_sync(self, epoch, metrics)
                if self.is_main_process:
                    self._log_metrics(epoch, metrics)
                if self.global_step % self.args.eval_every_steps == 0:
                    self.accelerator.wait_for_everyone()
                    eval_metrics = self.evaluate(self.global_step, epoch)
                    if self.is_main_process and eval_metrics:
                        self.accelerator.log(eval_metrics, step=self.global_step)
                    self.model.train()

                if self.global_step % self.args.save_every_steps == 0:
                    self._save_ckpt(epoch, self.global_step)

        return self.global_step >= self.total_steps

    def train(self):
        self.model.train()
        self.accelerator.print(
            f"=== Training Configuration ===\n"
            f"  Epochs:                {self.args.num_epochs}\n"
            f"  Batch size per GPU:    {self.args.batch_size}\n"
            f"  Gradient accumulation: {self.args.gradient_accumulation_steps}\n"
            f"  Total optimization steps: {self.total_steps}\n"
            f"  Learning rate:         {self.args.lr}\n"
            f"  Warmup rate:           {self.args.warmup_rate}\n"
            f"  Warmup steps:          {int(self.args.warmup_rate * self.total_steps)}\n"
            f"  Mixed precision:       {self.args.mixed_precision}\n"
            f"  Seed:                  {self.args.seed}\n"
            f"  Number of GPUs:        {self.accelerator.num_processes}\n"
            f"  Rank:                  {self.accelerator.process_index}\n"
        )

        for cb in self.callbacks:
            cb.on_train_begin(self)

        if self.is_iterable_dataset:
            dataloader_iter = iter(self.train_dataloader)
            data_step = 0
            for epoch in range(self.args.num_epochs):
                for cb in self.callbacks:
                    cb.on_epoch_begin(self, epoch)
                if hasattr(self.train_dataloader, "set_epoch"):
                    self.train_dataloader.dataset.set_epoch(epoch)

                epoch_end_step = (epoch + 1) * self.args.steps_per_epoch
                stop_early = False
                while data_step < epoch_end_step:
                    try:
                        sample = next(dataloader_iter)
                    except StopIteration:
                        dataloader_iter = iter(self.train_dataloader)
                        sample = next(dataloader_iter)

                    for cb in self.callbacks:
                        cb.on_step_begin(self, epoch, data_step, sample)

                    stop_early = self._run_training_step(epoch, data_step, sample)
                    data_step += 1
                    if stop_early:
                        break
                for cb in self.callbacks:
                    cb.on_epoch_end(self, epoch)

                self.accelerator.wait_for_everyone()
                self._save_ckpt(epoch, self.global_step)
                if stop_early:
                    break
        else:
            for epoch in range(self.args.num_epochs):
                for cb in self.callbacks:
                    cb.on_epoch_begin(self, epoch)
                stop_early = False
                for step, sample in enumerate(self.train_dataloader):
                    for cb in self.callbacks:
                        cb.on_step_begin(self, epoch, step, sample)
                    stop_early = self._run_training_step(epoch, step, sample)
                    if stop_early:
                        break

                for cb in self.callbacks:
                    cb.on_epoch_end(self, epoch)

                self.accelerator.wait_for_everyone()
                self._save_ckpt(epoch, self.global_step)
                if stop_early:
                    break
        self.accelerator.end_training()
        self.accelerator.print('Training finished!')

    def evaluate(self, global_step, epoch):
        self.model.eval()
        self.accelerator.print(f"=== Starting Evaluation (Epoch {epoch + 1}, Step {global_step}) ===")
        gathered_outputs = {}
        if self.is_main_process:
            from tqdm import tqdm
            eval_iter = tqdm(self.eval_dataloader, desc='Eval Progress')
        else:
            eval_iter = self.eval_dataloader

        with torch.no_grad():
            for sample in eval_iter:
                with self.accelerator.autocast():
                    step_metrics = self.eval_step(sample)
                gathered_batch = self.accelerator.gather_for_metrics(step_metrics)
                for k, v in gathered_batch.items():
                    if k not in gathered_outputs:
                        gathered_outputs[k] = []

                    if isinstance(v, torch.Tensor):
                        gathered_outputs[k].append(v.detach().cpu())
                    else:
                        gathered_outputs[k].append(v)
        final_metrics = {}

        if self.is_main_process:
            for k, v in gathered_outputs.items():
                if isinstance(v[0], torch.Tensor):
                    gathered_outputs[k] = torch.cat(v, dim=0).numpy()
                else:
                    gathered_outputs[k] = np.array(v)

            for k, v in gathered_outputs.items():
                if v.ndim == 1 and (v.dtype.kind in 'ifc'):
                    final_metrics[k] = np.mean(v)
        for cb in self.callbacks:
            cb.on_evaluate_end(self, global_step, epoch, gathered_outputs, final_metrics)

        if self.is_main_process:
            log_str = f"=== Eval Results (Epoch {epoch + 1}, Step {global_step}) ===\n  "
            log_str += " | ".join([
                f"{k}: {v:.4f}" if isinstance(v, (float, np.float32, np.float64)) else f"{k}: {v}"
                for k, v in final_metrics.items()
            ])
            self.accelerator.print(log_str)

        self.accelerator.wait_for_everyone()
        return final_metrics
