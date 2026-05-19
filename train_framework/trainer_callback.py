import torch


class TrainerCallback:

    def on_train_begin(self, trainer): pass

    def on_epoch_begin(self, trainer, epoch): pass

    def on_step_begin(self, trainer, epoch, step, sample): pass

    def on_train_step_end(self, trainer, epoch, step, metrics): pass

    def on_gradient_sync(self, trainer, epoch, metrics): pass

    def on_epoch_end(self, trainer, epoch): pass

    def on_evaluate_end(self, trainer, step, epoch, gathered_outputs, final_metrics): pass


class MoELoadBalancingCallback(TrainerCallback):
    def __init__(self, n_routed_experts: int):
        self.n_routed_experts = n_routed_experts
        self.expert_accum = {}
        self.moe_layers = {}

    def on_train_begin(self, trainer):
        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
        if hasattr(unwrapped_model, "model") and hasattr(unwrapped_model.model, "layers"):
            layers = unwrapped_model.model.layers
        elif hasattr(unwrapped_model, "layers"):
            layers = unwrapped_model.layers
        else:
            return

        for layer_ix, layer in enumerate(layers):
            if hasattr(layer, 'moe') and hasattr(layer.moe, 'gate'):
                self.moe_layers[layer_ix] = layer
                self.expert_accum[layer_ix] = torch.zeros(
                    self.n_routed_experts, device=trainer.accelerator.device
                )

    def on_train_step_end(self, trainer, epoch, step, metrics):
        if "router_indices" in metrics:
            router_indices = metrics.pop("router_indices")
            if "router_logits" in metrics:
                metrics.pop("router_logits")

            for k, v in router_indices.items():
                if k in self.expert_accum:
                    expert_cnts = torch.bincount(
                        trainer.accelerator.gather(v).flatten(),
                        minlength=self.n_routed_experts
                    )
                    self.expert_accum[k] += expert_cnts

    def on_gradient_sync(self, trainer, epoch, metrics):
        if not self.moe_layers:
            return

        with torch.no_grad():
            for layer_ix, layer in self.moe_layers.items():
                if layer_ix not in self.expert_accum:
                    continue

                gate = layer.moe.gate
                total_counts = self.expert_accum[layer_ix]
                mean_load = total_counts.mean()
                std_load = total_counts.std()
                cv_load = std_load / (mean_load + 1e-8)
                probs = total_counts / (total_counts.sum() + 1e-10)
                entropy = -torch.sum(probs * torch.log(probs + 1e-10))

                if mean_load > 0 and hasattr(gate, 'e_score_correction_bias'):
                    smooth_counts = total_counts + 1.
                    target_bias = -torch.log(smooth_counts / mean_load)
                    target_bias = torch.clamp(target_bias, min=-2., max=2.)
                    ema_decay = 0.98

                    gate.e_score_correction_bias.mul_(ema_decay).add_(
                        (1 - ema_decay) * target_bias.to(gate.e_score_correction_bias.device)
                    )
                    bias = gate.e_score_correction_bias
                    metrics[f'layer_{layer_ix}/bias_mean'] = bias.mean().item()
                    metrics[f'layer_{layer_ix}/bias_std'] = bias.std().item()

                metrics.update({
                    f"layer_{layer_ix}/load_mean": mean_load.item(),
                    f"layer_{layer_ix}/load_std": std_load.item(),
                    f"layer_{layer_ix}/load_cv": cv_load.item(),
                    f"layer_{layer_ix}/load_entropy": entropy.item(),
                })

                n_experts = getattr(gate, 'n_routed_experts', self.n_routed_experts)
                metrics.update({
                    f'layer_{layer_ix}/expert_{expert_id}_count': total_counts[expert_id].item()
                    for expert_id in range(n_experts)
                })

                self.expert_accum[layer_ix].zero_()
