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
