"""Compare the same observed ground pixels at the interior and retained tile edge."""

import torch
from torch.nn import functional as F


def translated_tile(inputs, index, axis, shift, output_scale, sensors):
    """Shift aligned 10 m tensors; invalidate the newly exposed strip in every slot."""
    return translate_view(inputs, index, ((axis, shift),), output_scale, sensors)


def translate_view(inputs, index, shifts, output_scale, sensors):
    view = {}
    for name, value in inputs.items():
        if name in ("_temporal_indices", "_temporal_metadata"):
            continue  # The encoder rebuilds its ragged indices for this single tile.
        if name == "target_time":
            view[name] = {k: t[index : index + 1] for k, t in value.items()}
            continue
        tile = value[index : index + 1]
        if tile.ndim >= 4 and tile.shape[-2:] == inputs[sensors[0]].shape[-2:]:
            for axis, shift in shifts:
                if shift:
                    offset = shift * output_scale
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


def full_tile_consistency(original, shifted, samples, times, index, delta, shifted_valid,
                          scales, min_land_fraction):
    """Compare aligned ground pixels, teaching from the view with more edge clearance."""
    from hydrostate.models.manual_cover_supervision import COVER

    height, width = original["water"].shape[-2:]
    dy, dx = delta

    def overlap(field, y, x):
        return field[..., max(0, -y):min(height, height-y),
                     max(0, -x):min(width, width-x)]

    def source(field):
        return overlap(field[index:index+1], dy, dx)

    def moved(field):
        return overlap(field, -dy, -dx)

    y = torch.arange(height, device=shifted_valid.device)
    x = torch.arange(width, device=y.device)
    distance = torch.minimum(torch.minimum(y, height-1-y)[:, None],
                             torch.minimum(x, width-1-x)[None, :])
    a, b = overlap(distance, dy, dx), moved(distance)
    # Ties use the original view, which has no artificially missing input strip.
    original_teacher = a >= b
    outer = torch.minimum(a, b) < 2
    valid = source(samples["prediction_valid"]).bool() & moved(shifted_valid)

    def discrepancy(task, scale=1.0):
        first, second = source(original[task]).float(), moved(shifted[task]).float()
        teacher = torch.where(original_teacher, first, second).detach()
        student = torch.where(original_teacher, second, first)
        residual = torch.where(valid, student - teacher, 0.0) / scale
        return F.huber_loss(residual, torch.zeros_like(residual), reduction="none")

    def supported_fractions(predictions):
        # A water-only manual label also bounds the total area left for land and ice.
        fractions = torch.cat(predictions, dim=1).detach().float()
        for prefix in ("", "manual_"):
            labels, masks = [], []
            for name, prior in zip(COVER, fractions.split(1, dim=1)):
                key = prefix + name
                if key in samples and key + "_valid" in samples:
                    label = source(samples[key]).float()
                    mask = source(samples[key + "_valid"]).bool() & torch.isfinite(label)
                else:
                    label, mask = prior, torch.zeros_like(prior, dtype=torch.bool)
                labels.append(label)
                masks.append(mask)
            known = torch.cat(masks, dim=1)
            observed = torch.cat(labels, dim=1).clamp(0, 1).masked_fill(~known, 0)
            remaining = (1 - observed.sum(1, keepdim=True)).clamp_min(0)
            prior = fractions.masked_fill(known, 0)
            filled = observed + remaining * prior / prior.sum(1, keepdim=True).clamp_min(1e-8)
            fractions = torch.where(known.any(1, keepdim=True), filled, fractions)
        return dict(zip(COVER, fractions.detach().split(1, dim=1)))

    def same_time(name, task):
        return (times[name][index] == times[task][index]).all()

    def group_mean(error, weight):
        means, present = [], []
        for band in (outer, ~outer):
            w = weight * (band & valid)
            mass = w.sum()
            means.append((torch.where(w > 0, error, 0.0) * w).sum() / mass.clamp_min(1e-8))
            present.append(mass > 0)
        active = torch.stack(present)
        return torch.stack(means).sum() / active.sum().clamp_min(1), active.any()

    cover_error = torch.stack([discrepancy(t) for t in COVER]).mean(0)
    cover = group_mean(cover_error, torch.ones_like(cover_error))
    first = supported_fractions([source(original[t]) for t in COVER])
    second = supported_fractions([moved(shifted[t]) for t in COVER])
    first_land, second_land = first["land"], second["land"]
    sm_valid = (first_land > min_land_fraction) & (second_land > min_land_fraction)
    sm_valid &= same_time("land", "soil_moisture")
    if "soil_moisture_domain_valid" in samples:
        sm_valid &= source(samples["soil_moisture_domain_valid"]).bool()
    sm = group_mean(discrepancy("soil_moisture", scales["soil_moisture"]), sm_valid.float())

    et_error = torch.zeros_like(cover_error)
    et_mass = torch.zeros_like(cover_error)
    for name, task in zip(COVER, ("et_water", "et_ice", "et_land")):
        fraction = torch.where(original_teacher, first[name], second[name])
        weight = fraction * same_time(name, task)
        et_error += torch.where(weight > 0, discrepancy(task, scales[task]), 0.0) * weight
        et_mass += weight
    et = group_mean(et_error / et_mass.clamp_min(1e-8), et_mass)
    groups = (cover, sm, et)
    return dict(
        error=torch.stack([value for value, _ in groups]).sum()
        / torch.stack([present for _, present in groups]).sum().clamp_min(1),
        edge_cover_pixels=valid.sum(), edge_sm_pixels=(sm_valid & valid).sum(),
        edge_et_pixels=((et_mass > 0) & valid).sum(),
        edge_outer_pixels=(valid & outer).sum(),
    )
