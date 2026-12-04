from types import SimpleNamespace

import numpy as np
import pandas as pd

from hydrostate.datasets.guided_source_sampler import GuidedSourceSampler


class Component:
    def __init__(self, table):
        self.table = table

    def __len__(self):
        return len(self.table)


def test_guidance_shuffle_and_support(tmp_path):
    class Dataset:
        split = "train"
        product = Component(pd.DataFrame(dict(sample_id=[str(i) for i in range(40)])))
        sites = [
            SimpleNamespace(
                table=pd.DataFrame(
                    dict(
                        physical_group_id=np.arange(78) % 17,
                        valid_sm=[1] * 68 + [0] * 10,
                        valid_et=[0] * 68 + [1] * 10,
                    )
                )
            )
        ]
        offsets = [0, 40, 118]
        base_length = 118

        def __len__(self):
            return 149

    counts = Dataset.product.table.assign(
        soil_moisture=[1] * 9 + [0] * 31,
        et_ice=[1] * 12 + [0] * 28,
        water=100,
    )
    file = tmp_path / "counts.parquet"
    counts.to_parquet(file)
    sampler = GuidedSourceSampler(Dataset(), file)
    partners = []
    for epoch in (0, 1):
        sampler.set_epoch(epoch)
        batches = sampler.batches(epoch)
        flat = [i for batch in batches for i in batch]
        assert list(sampler) == flat
        assert sorted(flat) == list(range(149))
        assert len(batches[-1]) == 5
        for b in batches:
            assert sum(i < 40 for i in b) >= 2
            assert sum(40 <= i < 118 for i in b) >= 2
            assert max(b) >= 118
            if any(i < 9 for i in b):
                assert sum(i < 9 for i in b) >= 2
                assert any(40 <= i < 108 for i in b)
        partners.append(next(set(b) for b in batches if 0 in b))
    assert partners[0] != partners[1]


def test_epoch_counts_distinguish_guidance_opportunity_from_weight_change():
    import torch

    from hydrostate.engine.product_weight_counts import ProductWeightCountsHook

    hook = ProductWeightCountsHook()
    hook.before_train_epoch(None)
    for n, eligible, changed in ((3, 1, 2), (1, 0, 0)):
        hook.after_train_iter(
            None,
            0,
            outputs={
                "valid_count_et_ice": torch.tensor(n),
                "eligible_batches_et_ice": torch.tensor(eligible),
                "guided_count_et_ice": torch.tensor(changed),
            },
        )
    assert hook.totals["eligible_count_et_ice"].item() == 3
    assert hook.totals["valid_count_et_ice"].item() == 4
    assert hook.totals["guided_count_et_ice"].item() == 2
