"""Compare the same observed ground pixels at the interior and retained tile edge."""

import torch
from torch.nn import functional as F


def translated_tile(inputs, index, axis, shift, output_scale, sensors):
    """Shift aligned 10 m tensors; invalidate the newly exposed strip in every slot."""
    view = {}
    offset = shift * output_scale
    for name, value in inputs.items():
        if name in ("_temporal_indices", "_temporal_metadata"):
            continue  # The encoder rebuilds its ragged indices for this single tile.
        if name == "target_time":
            view[name] = {k: t[index : index + 1] for k, t in value.items()}
            continue
        tile = value[index : index + 1]
        if tile.ndim >= 4 and tile.shape[-2:] == inputs[sensors[0]].shape[-2:]:
            tile = tile.roll(offset, axis)
            start = 0 if offset > 0 else tile.size(axis) + offset
            tile.narrow(axis, start, abs(offset)).zero_()
        view[name] = tile
    present = torch.stack(
        [view[name + "_valid"].bool().all(dim=2).flatten(2).any(-1) for name in sensors], dim=-1
    ).cpu()
    view["sensor_valid"] = present & view["sensor_valid"].cpu()
    view["observation_time"] = view["observation_time"].masked_fill(~view["sensor_valid"], 0)
    return view


def edge_huber(original, shifted, valid, index, axis, shift, scales):
    """Two pixels of the retained 36-pixel core, compared to detached interior targets."""
    size = valid.size(axis)
    start = size - 4 if shift > 0 else 2

    def strip(field, offset):
        return field.narrow(axis, offset, 2).transpose(axis, -1)[..., 4:-4, :]

    anchor = start - shift
    observed = strip(valid[index : index + 1], anchor)
    error = shifted["et_water"].new_zeros((), dtype=torch.float32)
    count = observed.new_zeros((), dtype=torch.long)
    for surface, task in (("water", "et_water"), ("land", "et_land")):
        pure = strip(original[surface][index : index + 1].detach(), anchor) > 0.95
        keep = pure & observed
        teacher = strip(original[task][index : index + 1].detach(), anchor)
        residual = (strip(shifted[task], start).float() - teacher.float()).masked_fill(~keep, 0)
        residual = residual / scales[task]
        error = error + F.huber_loss(residual, torch.zeros_like(residual), reduction="sum")
        count = count + keep.sum()
    return error / count.clamp_min(1), count
