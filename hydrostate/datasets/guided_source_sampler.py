"""Mix windows without replacement to maximize within-output guidance opportunities."""

import numpy as np
import pandas as pd

from hydrostate.datasets.full_source_sampler import FullSourceSampler
from hydrostate.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module()
class GuidedSourceSampler(FullSourceSampler):
    def __init__(self, dataset, counts_file, seed=3407, batch_size=16):
        super().__init__(dataset, seed=seed, batch_size=batch_size)
        if batch_size < 6 or dataset.split != "train":
            raise ValueError("Guided batching requires a training split and batch size >= 6")
        table = pd.read_parquet(counts_file).set_index("sample_id")
        ids = dataset.product.table.sample_id
        if not table.index.is_unique or len(table) != len(ids) or not ids.isin(table.index).all():
            raise ValueError("Guidance counts do not match the selected training windows")
        self.names = list(table.columns)
        raw = table.loc[ids].to_numpy()
        if not np.issubdtype(raw.dtype, np.integer) or np.any(raw < 0):
            raise ValueError("Expected nonnegative integer observation counts")
        self.counts = raw.astype(np.int64)
        self.et_columns = np.array([name.startswith("et_") for name in self.names])
        self.single = self.names.index("soil_moisture")
        self.station = {}
        for site, offset in zip(dataset.sites, dataset.offsets[1:]):
            for idx, identity in enumerate(site.table.physical_group_id):
                self.station[offset + idx] = identity

    def _take_station(self, pool, assigned):
        if assigned:
            first = self.station[assigned[0]]
            for pos in range(len(pool) - 1, -1, -1):
                if self.station[pool[pos]] != first:
                    pool[pos], pool[-1] = pool[-1], pool[pos]
                    break
        return pool.pop()

    def batches(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)
        full, tail = divmod(self.n, self.batch_size)
        capacity = np.array([self.batch_size] * full + ([tail] if tail else []))
        size = len(capacity)
        bins = [[] for _ in capacity]

        # Reserve two station slots and a manual reference in complete batches.
        # A short final batch uses only the slots it actually has.
        refs = np.minimum(capacity, 3)
        room = np.minimum(capacity - refs, 2)
        remaining = len(self.product) - room.sum()
        if remaining < 0:
            raise ValueError("Too few products to cover every full batch")
        while remaining:
            available = np.flatnonzero(room < capacity - refs)
            if not len(available):
                raise ValueError("Insufficient slots for all product windows")
            chosen = rng.permutation(available)[:remaining]
            room[chosen] += 1
            remaining -= len(chosen)

        sm, et, manual = (rng.permutation(v).tolist() for v in (self.sm, self.et, self.manual))
        if (
            len(sm) < (refs >= 1).sum() + (refs == 3).sum() - min(len(et), full)
            or len(manual) < (refs >= 2).sum()
        ):
            raise ValueError("Insufficient station SM or manual references for guided batching")
        et_bins = rng.permutation(full)[: len(et)]
        has_et = np.zeros(size, dtype=bool)
        has_et[et_bins] = True
        for j in et_bins:
            bins[j].append(et.pop())
        for j in range(size):
            if refs[j] >= 1:
                bins[j].append(self._take_station(sm, bins[j]))
            if refs[j] >= 2:
                bins[j].append(manual.pop())
            if refs[j] == 3 and not has_et[j]:
                bins[j].append(self._take_station(sm, bins[j][:1]))

        # SMAP contributes one observation per window. Pair fresh random partners
        # before placing windows; an odd remainder stays with the last pair.
        smap = rng.permutation(np.flatnonzero(self.counts[:, self.single])).tolist()
        units = [smap[i : i + 2] for i in range(0, len(smap), 2)]
        if len(units) > 1 and len(units[-1]) == 1:
            last = units.pop()
            units[-1].extend(last)
        units.extend([int(i)] for i in np.flatnonzero(self.counts[:, self.single] == 0))
        rng.shuffle(units)
        et_counts = self.counts[:, self.et_columns]
        total = et_counts.sum(axis=0).clip(min=1)
        freq = (et_counts > 0).sum(axis=0).clip(min=1)
        units.sort(key=lambda u: (len(u), ((et_counts[u].sum(0) > 0) / freq).sum()), reverse=True)
        placed = np.zeros((size, len(total)), dtype=np.int64)
        for unit in units:
            candidates = np.flatnonzero(room >= len(unit))
            if not len(candidates):
                raise ValueError("Product group exceeds available batch capacity")
            inc = et_counts[unit].sum(axis=0)
            if inc.any():
                anchored = candidates[has_et[candidates]]
                if len(anchored):
                    candidates = anchored
                before = placed[candidates]
                after = before + inc
                gain = ((after * (after >= 2) - before * (before >= 2)) / total).sum(axis=1)
                candidates = candidates[gain == gain.max()]
            j = rng.choice(candidates)
            bins[j].extend(unit)
            placed[j] += inc
            room[j] -= len(unit)
        # A final singleton can remain after greedy placement. Exchange one
        # product window with another batch if every affected output keeps or
        # increases its guided count. Station and product quotas stay intact.
        self._repair_singletons(bins, placed, has_et, et_counts, rng)
        spare = rng.permutation(sm + et + manual).tolist()
        for batch, cap in zip(bins, capacity):
            batch.extend(spare.pop() for _ in range(cap - len(batch)))
            rng.shuffle(batch)
        if spare:
            raise RuntimeError("Unassigned training windows")
        # Keep the tail last so PyTorch's fixed-size batching preserves our groups.
        return [bins[i] for i in rng.permutation(full)] + bins[full:]

    def _repair_singletons(self, bins, placed, anchored, counts, rng):
        windows = rng.permutation(len(counts))
        owners = np.empty(len(counts), dtype=int)
        for j, batch in enumerate(bins):
            owners[[i for i in batch if i < len(counts)]] = j
        smap = self.counts[:, self.single] > 0
        for j in rng.permutation(len(bins)):
            if not anchored[j] or not (placed[j] == 1).any():
                continue
            for i in bins[j].copy():
                if i >= len(counts) or not ((placed[j] == 1) & (counts[i] > 0)).any():
                    continue
                others = windows[(owners[windows] != j) & (smap[windows] == smap[i])]
                k = owners[others]
                delta = counts[others] - counts[i]
                new_j, new_k = placed[j] + delta, placed[k] - delta
                old = (
                    placed[j] * (placed[j] >= 2) + placed[k] * (placed[k] >= 2) * anchored[k, None]
                )
                gain = new_j * (new_j >= 2) + new_k * (new_k >= 2) * anchored[k, None] - old
                improve = np.flatnonzero((gain >= 0).all(1) & (gain > 0).any(1))
                if len(improve):
                    n = rng.choice(improve)
                    other, dest = others[n], k[n]
                    bins[j][bins[j].index(i)] = other
                    bins[dest][bins[dest].index(other)] = i
                    owners[i], owners[other] = dest, j
                    placed[j], placed[dest] = new_j[n], new_k[n]

    def __iter__(self):
        return (i for batch in self.batches(self.epoch) for i in batch)

    def probe_indices(self, steps):
        # Exercise concurrent SM, ET and Cover guidance, interleaved with normal batches.
        batches = self.batches(0)
        et = set(self.et)
        heavy, ordinary = [], []
        for batch in batches:
            if len(batch) != self.batch_size:
                continue
            count = self.counts[[i for i in batch if i < len(self.product)]].sum(axis=0)
            intensive = count[self.single] >= 2 and not et.isdisjoint(batch)
            if intensive and (count[self.et_columns] >= 2).any():
                heavy.append(batch)
            else:
                ordinary.append(batch)
        return [i for j in range(steps) for i in (heavy if j % 2 == 0 else ordinary).pop()]
