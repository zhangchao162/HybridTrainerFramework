![](https://komarev.com/ghpvc/?username=zhangchao162&repo=HybridTrainerFramework)              
# GenericTrainer — 通用分布式训练框架

基于 HuggingFace `Accelerate` 构建的通用分布式深度学习训练框架，提供可扩展的回调系统和开箱即用的训练流水线。

## 特性

- **多 GPU 训练** — 通过 `accelerate` 支持 DDP 和 DeepSpeed
- **混合精度** — bf16 / fp16 / fp32
- **回调系统** — 可扩展的钩子架构，覆盖训练全生命周期（开始/结束、epoch、step、梯度同步、评估等）
- **流式数据集支持** — 原生 `IterableDataset` 支持大规模数据场景
- **自动断点续训** — 周期性保存 + 自动清理旧检查点
- **实验跟踪** — 内置 SwanLab 集成
- **MoE 支持** — 内置专家负载均衡回调（`MoELoadBalancingCallback`），可选开启

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

```python
from train_framework.trainer_args import TrainerArgs
from train_framework.trainer import GenericTrainer

# 继承 GenericTrainer 实现自定义训练器
class MyTrainer(GenericTrainer):
    def init_dataset(self) -> tuple[Dataset | IterableDataset, Dataset | IterableDataset]:
        # 返回 (train_dataset, eval_dataset)，每个元素为 Dataset 或 IterableDataset（支持流式读取 parquet 数据）
        pass

    def compute_metrics(self, logits, labels, **kwargs):
        acc = logits.argmax(-1).eq(labels).float().mean()
        return {"acc": acc}

    def train_step(self, sample, **kwargs):
        outputs = self.model(**sample)
        loss = outputs.loss
        self.accelerator.backward(loss)
        return {
            'train/loss': loss,
            'train/lr': self.scheduler.get_last_lr()[0],
        }

    def eval_step(self, sample, **kwargs):
        outputs = self.model(**sample)
        return self.compute_metrics(outputs.logits, sample['labels'])

# 配置并运行
args = TrainerArgs(
    train_sets="/path/to/train",
    val_sets="/path/to/val",
    batch_size=4,
    lr=3e-5,
    num_epochs=10,
    mixed_precision='bf16',
)
trainer = MyTrainer(model, args)
trainer.train()
```

## 包结构

```
train_framework/
├── __init__.py              # 公开 API 导出
├── trainer.py               # GenericTrainer 基类
├── trainer_args.py          # TrainerArgs 配置数据类
├── trainer_callback.py      # 回调系统 + MoE 负载均衡
├── pyproject.toml           # 构建配置
├── requirements.txt         # 依赖
├── LICENSE                  # Apache 2.0
└── README.md
```

## 核心组件

### GenericTrainer（`trainer.py`）

抽象基类训练器，提供完整训练流水线：
- Accelerator 初始化（自动识别 DDP / DeepSpeed / 混合精度）
- 自动训练循环，支持梯度累积
- 带 warmup 的余弦学习率调度
- 周期性评估与检查点保存
- 全阶段回调钩子
- `init_dataset` 需返回 `(train_dataset, eval_dataset)` 二元组
- 仅需实现 `train_step` / `eval_step` / `init_dataset` 即可接入

### Callback 系统（`trainer_callback.py`）

基于钩子的可扩展架构，支持在训练各阶段注入自定义逻辑：
- `on_train_begin` / `on_train_end`
- `on_epoch_begin` / `on_epoch_end`
- `on_step_begin` / `on_step_end`
- `on_gradient_sync`
- `on_evaluate`

内置 `MoELoadBalancingCallback`：自动平衡 MoE 模型的专家使用率，非 MoE 模型无需启用。

### TrainerArgs（`trainer_args.py`）

类型安全的配置数据类，提供合理的默认值，支持所有常见训练配置项。

