"""Measure each selected product window on the configured training loss supports."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from mmengine.config import Config
from torch.utils.data import DataLoader

from hydrostate.data.retrieval.contract import OUTPUT_SCALE
from hydrostate.data.retrieval.statistics import _RetrievalSupportDataset
from hydrostate.datasets.collate import hydro_collate
from hydrostate.models.hydrostate_model import supervision_values
from hydrostate.models.water_soil_coupling import WaterSoilCoupling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = Config.fromfile(str(args.config), import_custom_modules=False)
    opts = cfg.train_dataloader.dataset
    manifest = Path(opts.selection_root) / "train_0.parquet"
    ds = _RetrievalSupportDataset(manifest, "train", data_root=opts.data_root)
    coupling = WaterSoilCoupling(**cfg.model.water_soil_coupling)
    loader = DataLoader(ds, batch_size=8, num_workers=args.workers, collate_fn=hydro_collate)
    rows = []
    for batch in loader:
        x, y = batch["inputs"], batch["data_samples"]
        observed = torch.stack([v.any(dim=1) for v in x.values()]).any(dim=0)
        y["prediction_valid"] = torch.nn.functional.avg_pool2d(observed.float(), OUTPUT_SCALE).eq(1)
        dummy = torch.zeros_like(y["water"])
        support = coupling.prepare({"soil_moisture": dummy}, y, supervision=True)
        counts = {}
        for name in ds.tasks:
            _, _, valid = supervision_values(name, dummy, y, support, ds.tasks)
            counts[name] = valid.flatten(1).sum(1).numpy()
        rows.append(pd.DataFrame(counts))
    result = pd.concat(rows, ignore_index=True)
    result.insert(0, "sample_id", ds.table.sample_id)
    stats = cfg.model.target_statistics
    import json
    expected = json.loads(Path(stats).read_text())["tasks"]
    for name in ds.tasks:
        if result[name].sum() != expected[name]["product_count"]:
            raise ValueError(f"{name}: eligible observation count differs from published statistics")
    tmp = args.output.with_suffix(".part")
    result.to_parquet(tmp, index=False)
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
