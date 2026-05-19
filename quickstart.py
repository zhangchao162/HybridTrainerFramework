import torch
from transformers import AutoConfig, AutoModel

from train_framework import GenericTrainer, TrainerArgs, MoELoadBalancingCallback


class DummyDataset(torch.utils.data.Dataset):
    def __init__(self, size=100, seq_len=128, vocab_size=26):
        self.size = size
        self.seq_len = seq_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return {
            "input_ids": torch.randint(0, self.vocab_size, (self.seq_len,)),
            "labels": torch.randint(0, self.vocab_size, (self.seq_len,)),
        }


class DummyMoEModel(torch.nn.Module):
    def __init__(self, vocab_size=26, hidden_size=256):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.head = torch.nn.Linear(hidden_size, vocab_size)
        self.config = TrainerArgs()
        self.config.n_routed_experts = 4
        self.config.pad_token_id = 0

    def forward(self, input_ids, labels=None, **kwargs):
        h = self.embed(input_ids)
        logits = self.head(h)
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1)
            )
        return type("Outputs", (), {
            "loss": loss,
            "logits": logits,
            "router_logits": {},
            "router_indices": {},
        })()


class QuickStartTrainer(GenericTrainer):
    def init_dataset(self):
        train_ds = DummyDataset(200)
        eval_ds = DummyDataset(50)
        return train_ds, eval_ds

    def compute_metrics(self, logits, labels, **kwargs):
        mask = labels != self.model_config.pad_token_id
        acc = logits.argmax(-1)[mask].eq(labels[mask]).float().mean()
        return {"token/acc": acc}

    def train_step(self, sample, **kwargs):
        outputs = self.model(
            input_ids=sample["input_ids"],
            labels=sample["labels"],
        )
        loss = outputs.loss
        self.accelerator.backward(loss)
        res = {
            "train/loss": loss,
            "train/lr": self.scheduler.get_last_lr()[0],
            "router_logits": {},
            "router_indices": {},
        }
        metrics = self.compute_metrics(outputs.logits, sample["labels"])
        res.update({f"train/{k}": v for k, v in metrics.items()})
        return res

    def eval_step(self, sample, **kwargs):
        outputs = self.model(
            input_ids=sample["input_ids"],
        )
        return self.compute_metrics(outputs.logits, sample["labels"])


if __name__ == "__main__":
    model = DummyMoEModel()

    args = TrainerArgs(
        batch_size=2,
        lr=3e-4,
        num_epochs=2,
        gradient_accumulation_steps=1,
        mixed_precision="no",
        output_home="./output_quickstart",
        project_name="quickstart_demo",
        eval_every_steps=10,
        save_every_steps=50,
        steps_per_epoch=10,
    )

    trainer = QuickStartTrainer(model, args)
    trainer.register_callback(
        MoELoadBalancingCallback(n_routed_experts=model.config.n_routed_experts)
    )
    trainer.train()
