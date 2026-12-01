"""The existing BDTA network with equal group weights and fixed source weights."""

import torch

from hydrostate.models.cosa.foundation_v2 import FoundationStageModelV2
from hydrostate.registry import MODELS

from .edge_consistency import edge_huber, translated_tile


@MODELS.register_module()
class FixedSupervisionBDTA(FoundationStageModelV2):
    def __init__(self, edge_weight=0.0, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= edge_weight < float("inf"):
            raise ValueError("edge_weight must be finite and nonnegative")
        self.edge_weight = edge_weight

    def loss(self, inputs, data_samples):
        if not self.edge_weight:
            return super().loss(inputs, data_samples)
        outputs = self._forward(inputs)
        losses = self._loss_from_outputs(outputs, self._land_samples(inputs, data_samples))
        index = torch.randint(inputs["sensor_valid"].shape[0], ()).item()
        axis, shift = ((-2, -8), (-2, 8), (-1, -8), (-1, 8))[torch.randint(4, ()).item()]
        view = translated_tile(
            inputs, index, axis, shift, self.output_scale, self.encoder.input_keys
        )
        if view["sensor_valid"].any():
            scales = {
                t: self.loss_module.target_std[self.loss_module.tasks.index(t)]
                for t in ("et_water", "et_land")
            }
            error, count = edge_huber(
                outputs,
                self._forward(view),
                data_samples["prediction_valid"],
                index,
                axis,
                shift,
                scales,
            )
        else:
            error = outputs["et_water"].new_zeros(())
            count = error.new_zeros((), dtype=torch.long)
        losses.update(loss_edge_et=self.edge_weight * error, edge_et_pixels=count.float())
        return losses

    def _loss_from_outputs(self, outputs, data_samples, auxiliary=None, auxiliary_weights=None):
        terms = super()._loss_from_outputs(outputs, data_samples, auxiliary, auxiliary_weights)
        for group, tasks in self.expert_groups.items():
            present = torch.stack([terms[f"valid_count_{t}"] > 0 for t in tasks])
            errors = torch.stack([terms.pop(f"loss_{t}") for t in tasks])
            terms[f"loss_product_{group}"] = errors.sum() / (9 * present.sum().clamp_min(1))
        return terms
