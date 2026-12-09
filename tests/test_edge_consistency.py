import pytest
import torch

from hydrostate.models.cosa.edge_consistency import edge_huber, translated_tile


@pytest.mark.parametrize(("axis", "shift"), [(-2, -8), (-2, 8), (-1, -8), (-1, 8)])
def test_translation_and_edge_gradient(axis, shift):
    surface = torch.ones(2, 1, 40, 40)
    teacher = torch.arange(3200, dtype=torch.float32).reshape_as(surface).requires_grad_()
    raster = teacher.detach().repeat_interleave(3, -1).repeat_interleave(3, -2)[:, None]
    inputs = dict(
        s1=raster,
        s1_valid=torch.ones_like(raster, dtype=torch.bool),
        sensor_valid=torch.ones(2, 1, 1, dtype=torch.bool),
        observation_time=torch.tensor([[[10]], [[20]]]),
        target_time={"water": torch.tensor([[1, 2], [3, 4]])},
    )
    view = translated_tile(inputs, 1, axis, shift, 3, ["s1"])
    assert view["target_time"]["water"].tolist() == [[3, 4]]
    assert view["s1_valid"].sum() == 96 * 120
    assert not view["s1"][~view["s1_valid"]].any()
    assert inputs["s1_valid"].all()
    student = (view["s1"][:, 0, :, ::3, ::3] + 1).requires_grad_()
    orig = dict(water=surface, land=surface * 0, et_water=teacher, et_land=teacher)
    shifted = dict(et_water=student, et_land=student)
    valid = surface.bool()
    scales = dict(et_water=1.0, et_land=1.0)
    loss, count = edge_huber(orig, shifted, valid, 1, axis, shift, scales)
    assert count == 64 and loss == 0.5
    loss.backward()
    assert teacher.grad is None
    assert student.grad.count_nonzero() == 64
    valid.zero_()
    loss, count = edge_huber(orig, shifted, valid, 1, axis, shift, scales)
    assert count == 0 and loss == 0


@pytest.mark.parametrize("batch", [10, 2, 1])
def test_training_loss_selects_one_tile_including_tail(batch):
    from types import SimpleNamespace

    from hydrostate.models.cosa.fixed_bdta import FixedSupervisionBDTA

    calls = []

    def forward(inputs):
        value = inputs["s1"][:, 0, :, ::3, ::3]
        calls.append(len(value))
        return dict(
            water=torch.ones_like(value),
            land=torch.zeros_like(value),
            et_water=value,
            et_land=value,
        )

    model = SimpleNamespace(
        edge_weight=0.1,
        edge_mode="retained_et",
        output_scale=3,
        encoder=SimpleNamespace(input_keys=["s1"]),
        loss_module=SimpleNamespace(tasks=["et_water", "et_land"], target_std=torch.ones(2)),
        _forward=forward,
        _land_samples=lambda _, s: s,
        _loss_from_outputs=lambda *_: {"loss_product_et": torch.tensor(2.0)},
    )
    values = torch.randn(batch, 1, 1, 120, 120)
    inputs = dict(
        s1=values,
        s1_valid=torch.ones_like(values, dtype=torch.bool),
        sensor_valid=torch.ones(batch, 1, 1, dtype=torch.bool),
        observation_time=torch.ones(batch, 1, 1, dtype=torch.long),
    )
    loss = FixedSupervisionBDTA.loss(
        model, inputs, dict(prediction_valid=torch.ones(batch, 1, 40, 40, dtype=torch.bool))
    )
    assert calls == [batch, 1]
    assert loss["edge_et_pixels"] == 64 and loss["loss_edge_et"] == 0
    assert loss["loss_product_et"] == 2


def test_full_tile_groups_support_and_teacher_direction():
    from hydrostate.models.cosa.edge_consistency import full_tile_consistency

    covers = ("water", "snow_ice", "land")
    tasks = (*covers, "soil_moisture", "et_water", "et_ice", "et_land")
    shape = (1, 1, 40, 40)
    a = {t: torch.full(shape, .3 if t in covers else 1., requires_grad=True) for t in tasks}
    b = {t: torch.full(shape, .4 if t in covers else 2., requires_grad=True) for t in tasks}
    valid = torch.ones(shape, dtype=torch.bool)
    samples = dict(prediction_valid=valid, manual_snow_ice=torch.zeros(shape),
                   manual_snow_ice_valid=valid)
    times = {t: torch.tensor([[1, 2]]) for t in tasks}
    scales = dict.fromkeys(tasks, 2.)
    loss = full_tile_consistency(a, b, samples, times, 0, (8, 8), valid, scales, .01)
    assert loss["edge_cover_pixels"] == 32**2
    assert 0 < loss["edge_outer_pixels"] < 32**2
    assert loss["edge_sm_pixels"] == 32**2
    loss["error"].backward()
    # (0,0) in the original is seen at (8,8) in the translated view, and vice versa
    # at the opposite corner. The less central view alone receives the gradient.
    for task in ("water", "land", "snow_ice", "soil_moisture", "et_water", "et_land"):
        assert a[task].grad[0, 0, 0, 0] != 0 and b[task].grad[0, 0, 8, 8] == 0
        assert a[task].grad[0, 0, 31, 31] == 0 and b[task].grad[0, 0, 39, 39] != 0
    assert not b["et_ice"].grad.any()
    samples["manual_snow_ice"].fill_(1.)
    samples["manual_land"] = torch.zeros(shape)
    samples["manual_land_valid"] = valid
    for t in tasks:
        a[t].grad = b[t].grad = None
    loss = full_tile_consistency(a, b, samples, times, 0, (8, 8), valid, scales, .01)
    assert loss["edge_sm_pixels"] == 0
    loss["error"].backward()
    assert b["et_ice"].grad[0, 0, 39, 39] != 0
    assert not b["soil_moisture"].grad.any()
    empty = full_tile_consistency(a, b, samples, times, 0, (8, 8), ~valid, scales, .01)
    assert empty["error"] == empty["edge_cover_pixels"] == 0


def test_full_tile_artificial_shift_preserves_aligned_predictions():
    from types import SimpleNamespace

    from hydrostate.models.cosa.fixed_bdta import FixedSupervisionBDTA

    raw = torch.rand(2, 1, 1, 120, 120)
    tasks = ("water", "snow_ice", "land", "soil_moisture", "et_water", "et_ice", "et_land")
    inputs = dict(s1=raw, s1_valid=torch.ones_like(raw, dtype=torch.bool),
                  sensor_valid=torch.ones(2, 1, 1, dtype=torch.bool),
                  observation_time=torch.ones(2, 1, 1, dtype=torch.long),
                  target_time={t: torch.ones(2, 2, dtype=torch.long) for t in tasks})
    calls = []

    def forward(view):
        calls.append(len(view["s1"]))
        return dict.fromkeys(tasks, view["s1"][:, 0, :, ::3, ::3])

    model = SimpleNamespace(edge_mode="full_tile", edge_weight=.1, output_scale=3,
                            encoder=SimpleNamespace(input_keys=["s1"]), _forward=forward,
                            water_soil_coupling=SimpleNamespace(min_land_fraction=.01),
                            loss_module=SimpleNamespace(tasks=tasks, target_std=torch.ones(7)),
                            _loss_from_outputs=lambda *_: {}, _land_samples=lambda _, s: s)
    model._full_tile_loss = FixedSupervisionBDTA._full_tile_loss.__get__(model)
    samples = dict(prediction_valid=torch.ones(2, 1, 40, 40, dtype=torch.bool))
    losses = FixedSupervisionBDTA.loss(model, inputs, samples)
    assert calls == [2, 1]
    assert losses["loss_edge_joint"] == 0
    assert losses["edge_cover_pixels"] in (32**2, 32*40)


def test_water_only_reference_excludes_unobserved_land_and_ice():
    from hydrostate.models.cosa.edge_consistency import full_tile_consistency

    tasks = ("water", "snow_ice", "land", "soil_moisture", "et_water", "et_ice", "et_land")
    valid = torch.ones(1, 1, 40, 40, dtype=torch.bool)
    a = {t: valid.float() / 3 for t in tasks}
    b = {t: v.clone() for t, v in a.items()}
    for name in ("et_land", "et_ice", "soil_moisture"):
        b[name] += 1
    samples = dict(prediction_valid=valid, manual_water=valid.float(), manual_water_valid=valid)
    times = {t: torch.tensor([[1, 2]]) for t in tasks}
    scales = dict.fromkeys(tasks, 1.0)
    result = full_tile_consistency(a, b, samples, times, 0, (-8, 0), valid, scales, .01)
    assert result["error"] == result["edge_sm_pixels"] == 0
    assert result["edge_et_pixels"] == 32 * 40
    times["et_water"] = torch.tensor([[8, 9]])
    result = full_tile_consistency(a, b, samples, times, 0, (-8, 0), valid, scales, .01)
    assert result["edge_et_pixels"] == 0
