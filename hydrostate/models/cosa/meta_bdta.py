"""Train product weights against trusted observations through a shared virtual SGD step."""

from contextlib import ExitStack

import torch
from torch import nn
from torch.nn import functional as F

from hydrostate.models.heads import activate_prediction
from hydrostate.models.hydrostate_model import supervision_values
from hydrostate.models.manual_cover_supervision import COVER, manual_cover_loss
from hydrostate.models.site_supervision import station_values
from hydrostate.registry import MODELS

from .fixed_bdta import FixedSupervisionBDTA
from .trusted_bdta import standard_errors


def shifted_logits(logits, bias, update):
    """After the last shared restore bias all paths to raw logits are affine.

    Use J @ update for the exact virtual logits, retaining the sampled router gates
    and validity masks without replaying the backbone or touching model parameters.
    """
    values = tuple(logits.values())
    probes = tuple(torch.zeros_like(v, requires_grad=True) for v in values)
    transpose = torch.autograd.grad(values, bias, probes, create_graph=True, retain_graph=True)[0]
    shifts = torch.autograd.grad(transpose, probes, update, create_graph=True)
    return {k: v.detach().float() + d.float() for k, v, d in zip(logits, values, shifts)}


@MODELS.register_module()
class MetaWeightedBDTA(FixedSupervisionBDTA):
    def __init__(self, scene_features, **kwargs):
        super().__init__(**kwargs)
        self.task_embedding = nn.Embedding(len(self.tasks), 4)
        self.weight_head = nn.Sequential(nn.Linear(13, 16), nn.SiLU(), nn.Linear(16, 1))
        # Preserve the common model, weight head and subsequent sampler/router RNG.
        with torch.random.fork_rng(devices=[]):
            self.scene_projection = (
                nn.Linear(self.decoder.head_channels * 4, 8) if scene_features else None
            )
        nn.init.zeros_(self.weight_head[-1].weight)
        nn.init.zeros_(self.weight_head[-1].bias)

    def _reference(self, outputs, samples):
        cover = manual_cover_loss(outputs, samples, weight=1)
        available = [
            torch.stack(
                [
                    (samples["manual_" + t + "_valid"].bool() & samples["prediction_valid"]).any()
                    for t in COVER
                ]
            ).any()
        ]
        losses = [cover]
        for name, (pred, target, valid) in station_values(outputs, samples).items():
            scale = self.site_objective.target_std[self.site_objective.names.index(name)]
            losses.append(
                standard_errors(pred, target, valid, scale).sum() / valid.sum().clamp_min(1)
            )
            available.append(valid.any())
        return torch.stack(losses).sum() / 3, torch.stack(available).all() & (len(losses) == 3)

    def _weights(self, task, error, scene, samples, support):
        index = self.tasks.index(task)
        features = [
            self.task_embedding.weight[index].expand(*error.shape, -1),
            error.detach().log1p().unsqueeze(-1),
        ]
        if scene is not None:
            if task in COVER:
                value = scene.permute(0, 2, 3, 1).unsqueeze(1)
            elif task == "soil_moisture":
                value = support.project(scene).permute(0, 2, 3, 1).unsqueeze(1)
            else:
                weights = samples[task + "_native_weights"].float()
                value = torch.einsum("bnhw,bchw->bnc", weights, scene)
            features.append(value)
        else:
            features.append(error.new_zeros((*error.shape, 8)))
        return 2 * self.weight_head(torch.cat(features, dim=-1)).squeeze(-1).float().sigmoid()

    def loss(self, inputs, data_samples):
        samples = self._land_samples(inputs, data_samples)
        logits, scenes, projected = {}, {}, {}

        def project(group):
            def capture(module, args):
                projected[group] = self.scene_projection(args[0].detach()).permute(0, 3, 1, 2)

            return capture

        def observe(group, task, value, valid):
            logits[task] = value
            if self.scene_projection is not None:
                scenes[task] = F.interpolate(
                    projected[group].masked_fill(~valid, 0),
                    size=value.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).float()

        with ExitStack() as stack:
            if self.scene_projection is not None:
                for group, fuse in self.decoder.fuse.items():
                    stack.enter_context(fuse.register_forward_pre_hook(project(group)))
            outputs, _ = self._run_stages(inputs, observe_logit=observe)
        support = self.water_soil_coupling.prepare(outputs, samples, supervision=True)
        reference, complete = self._reference(outputs, samples)
        terms = {"loss_trusted": (2 / 3) * reference, "meta_calibration_batches": complete.float()}
        # Calibrate on batches with all three reference sources; all remaining
        # product batches still use the learned rule, including singleton labels.
        calibrate = bool(complete)
        virtual_product = reference.new_zeros(())
        for group, tasks in self.expert_groups.items():
            present, direct, virtual = [], [], []
            for task in tasks:
                pred, target, valid = supervision_values(
                    task, outputs[task], samples, support, self.task_specs
                )
                scale = self.loss_module.target_std[self.loss_module.tasks.index(task)]
                err = standard_errors(pred, target, valid, scale)
                factor = self._weights(task, err, scenes.get(task), samples, support)
                q = samples.get(task + "_weight", valid).detach().float().masked_fill(~valid, 0)
                count = valid.sum()
                base = err * q / count.clamp_min(1)
                direct.append((factor.detach() * base).sum())
                if calibrate:
                    virtual.append((factor * base).sum())
                present.append(count > 0)
                terms["valid_count_" + task] = count.float()
                terms["guided_count_" + task] = (
                    ((q > 0) & ~torch.isclose(factor.detach(), torch.ones_like(factor)))
                    .sum()
                    .float()
                )
            divisor = 9 * torch.stack(present).sum().clamp_min(1)
            terms["loss_product_" + group] = torch.stack(direct).sum() / divisor
            if calibrate:
                virtual_product = virtual_product + torch.stack(virtual).sum() / divisor
        if calibrate:
            bias = self.decoder.stages[-1].restore.bias
            step = -0.1 * torch.autograd.grad(virtual_product, bias, create_graph=True)[0]
            raw = shifted_logits(logits, bias, step)
            future = self._constrain_outputs(
                {k: activate_prediction(v, self.activations[k]) for k, v in raw.items()}
            )
            meta, _ = self._reference(future, samples)
            parameters = [*self.task_embedding.parameters(), *self.weight_head.parameters()]
            if self.scene_projection is not None:
                parameters.extend(self.scene_projection.parameters())
            gradients = torch.autograd.grad(meta, parameters, retain_graph=True)
            # Give only the weighting network the outer gradient. The ordinary
            # model step sees the direct trusted/product objectives above.
            terms["loss_weight_meta"] = sum(
                ((p - p.detach()) * g.detach()).sum() for p, g in zip(parameters, gradients)
            )
            terms["meta_reference"] = meta.detach()
        return terms
