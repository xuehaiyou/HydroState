import torch

from hydrostate.models.cosa.meta_bdta import shifted_logits


def test_shared_virtual_step_matches_recomputed_logits_and_cross_task_meta_gradient():
    torch.manual_seed(310)
    bias = torch.randn(4, requires_grad=True)
    a, b = torch.randn(2, 4), torch.randn(3, 4)
    logit = torch.tensor(0.0, requires_grad=True)
    raw = {"product": a @ bias, "reference": b @ bias}
    product = 2 * logit.sigmoid() * raw["product"].square().mean()
    delta = -0.1 * torch.autograd.grad(product, bias, create_graph=True)[0]
    shifted = shifted_logits(raw, bias, delta)
    ref = (b @ (bias + delta)).sigmoid().square().mean()
    via_shift = shifted["reference"].sigmoid().square().mean()
    torch.testing.assert_close(via_shift, ref)
    g = torch.autograd.grad(via_shift, logit, retain_graph=True)[0]
    torch.testing.assert_close(g, torch.autograd.grad(ref, logit)[0])
    assert g.abs() > 0
