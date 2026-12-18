"""Optional filename-aligned sampling weights for paired P/S datasets."""
import csv,math
from pathlib import Path
import torch
from torch.utils.data import WeightedRandomSampler

def sample_names(dataset):
    if hasattr(dataset,'target_p_filenames'):
        return [Path(p).name for p in dataset.target_p_filenames]
    if hasattr(dataset,'base'):
        names=sample_names(dataset.base)
        return [names[i] for i in dataset.indices] if hasattr(dataset,'indices') else names
    raise TypeError('Cannot align P/S sampling weights to this dataset')

def make_weighted_sampler(dataset,path,seed=None):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    weights={}
    for row in rows:
        name=row['filename'];weight=float(row['weight'])
        if name in weights or not math.isfinite(weight) or weight<=0:
            raise ValueError(f'Invalid or duplicate sampling weight for {name}')
        weights[name]=weight
    names=sample_names(dataset)
    missing=set(names)-set(weights)
    if missing:raise ValueError(f'Sampling weights missing {len(missing)} retained P/S files')
    if not names:raise ValueError('Cannot sample an empty dataset')
    generator=torch.Generator()
    if seed is not None:generator.manual_seed(seed)
    else:generator.seed()
    return WeightedRandomSampler(torch.tensor([weights[name] for name in names],dtype=torch.double),
        num_samples=len(names),replacement=True,generator=generator)
