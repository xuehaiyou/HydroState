"""Compare coverage of eligible product observations under equal epoch budgets."""

import argparse
import hashlib

import numpy as np
from mmengine.config import Config
from mmengine.registry import init_default_scope

from hydrostate.data.gee.contracts import atomic_json
from hydrostate.datasets.full_source_sampler import FullSourceSampler
from hydrostate.datasets.guided_source_sampler import GuidedSourceSampler
from hydrostate.registry import DATASETS


def audit(guided, sampler, epochs=3):
    reference = np.zeros((len(guided), 3), dtype=bool)
    reference[guided.sm, 0] = True
    reference[guided.et, 1] = True
    reference[guided.manual, 2] = True
    group = [0 if n == "soil_moisture" else 1 if n.startswith("et_") else 2 for n in guided.names]
    results = []
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        order = np.array(list(sampler), dtype=np.int64)
        if not np.array_equal(np.sort(order), np.arange(len(guided))):
            raise ValueError("Epoch is not exhaustive and unique")
        count = np.zeros(len(group), dtype=np.int64)
        minima = np.full(3, sampler.batch_size)
        for offset in range(0, len(order), sampler.batch_size):
            batch = order[offset : offset + sampler.batch_size]
            product = batch[batch < len(guided.product)]
            sm, et, manual = reference[batch].sum(axis=0)
            if len(batch) == sampler.batch_size:
                minima = np.minimum(minima, [len(product), sm + et, manual])
            observed = guided.counts[product].sum(axis=0)
            count += observed * (observed >= 2) * (np.array([sm, et, manual])[group] > 0)
        results.append(
            dict(
                epoch=epoch,
                sequence_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
                min_product_station_manual=minima.tolist(),
                eligible=dict(zip(guided.names, count.tolist())),
            )
        )
    if len({r["sequence_sha256"] for r in results}) != epochs:
        raise ValueError("Epoch shuffle did not change the sequence")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("output")
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    init_default_scope("hydrostate")
    ds = DATASETS.build(dict(cfg.train_dataloader.dataset))
    seed = cfg.randomness.seed
    opts = dict(cfg.train_dataloader.sampler)
    opts.pop("type")
    sampler = GuidedSourceSampler(ds, **opts, seed=seed)
    old = FullSourceSampler(ds, seed=seed, batch_size=sampler.batch_size)
    baseline = audit(sampler, old)
    result = audit(sampler, sampler)
    atomic_json(
        args.output,
        dict(
            total=dict(zip(sampler.names, sampler.counts.sum(axis=0).tolist())),
            baseline=baseline,
            guided=result,
        ),
    )
