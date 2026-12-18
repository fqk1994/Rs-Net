"""Filter silent paired samples in memory; source MAT files are never written."""
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset
from rsnet.data.dataset_ps import _load_mat_field, _to_tensor


class WeakSampleFilteredDataset(Dataset):
    """Keep a sample unless normalized input, P and S are all below threshold.

    Scan deterministic full patches before DataLoader sampling. Do not drop
    normal pure-P or pure-S examples. RMS uses float64 to avoid underflow.
    """
    def __init__(self, normalized_dataset, threshold=1e-3):
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError('Weak sample threshold must be finite and positive.')
        self.base = normalized_dataset
        self.threshold = threshold
        source = normalized_dataset.base
        self.indices, self.excluded_files = [], []
        patch = getattr(source, 'img_options', {}).get('patch_size')
        for index, (pf, sf) in enumerate(zip(source.target_p_filenames, source.target_s_filenames)):
            p = _to_tensor(_load_mat_field(pf))
            s = _to_tensor(_load_mat_field(sf)) * source.s_polarity
            if p.shape != s.shape or not torch.isfinite(p).all() or not torch.isfinite(s).all():
                raise ValueError(f'Invalid paired data: {pf}, {sf}')
            if patch is not None and p.shape[-2:] != (patch, patch):
                raise ValueError('v2 weak filtering expects pre-extracted patches matching patch_size; '
                                 f'{pf} has shape {tuple(p.shape)}.')
            inp = p + s
            scale = inp.abs().max().clamp_min(1e-8)
            rms = [float((value / scale).double().square().mean().sqrt()) for value in (inp, p, s)]
            if max(rms) < threshold:
                self.excluded_files.append(Path(pf).name)
            else:
                self.indices.append(index)
        if not self.indices:
            raise ValueError('Weak sample filtering removed every sample; check data and threshold.')
        self.filter_report = {'total': len(source), 'retained': len(self.indices),
                              'excluded': len(self.excluded_files), 'threshold': threshold,
                              'criterion': 'max(normalized RMS input,P,S) < threshold',
                              'excluded_files': self.excluded_files}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.base[self.indices[index]]
