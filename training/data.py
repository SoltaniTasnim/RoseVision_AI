"""Original fixed split, image/mask loading and training sampler strata."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset
from common import TARGET_SIZE, augment_pair

def read_pair(path, masks):
    with Image.open(path) as f:
        image = f.convert('L')
    union = np.zeros((image.height, image.width), dtype=bool)
    for path_mask in masks:
        with Image.open(path_mask) as f:
            mask = f.convert('L')
        if mask.size != image.size:
            raise ValueError('Image and mask sizes differ')
        union |= np.asarray(mask) >= 128
    image = ImageOps.pad(image, TARGET_SIZE, method=Image.Resampling.BILINEAR, color=0)
    mask = ImageOps.pad(Image.fromarray(union.astype(np.uint8) * 255), TARGET_SIZE,
                        method=Image.Resampling.NEAREST, color=0)
    return (np.asarray(image, dtype=np.float32) / 255.0,
            (np.asarray(mask) >= 128).astype(np.float32), bool(union.any()))

MANIFEST = Path('v7_preparation/manifest_v7.csv')


SEED = 42


MIX = {('BUSBRA','benign'):.30, ('BUSBRA','malignant'):.20,
       ('BUSI','benign'):.20, ('BUSI','malignant'):.15, ('BUSI','normal'):.15}


def manifest(root):
    df = pd.read_csv(root / MANIFEST, keep_default_na=False)
    required = {'Source','Image','Masks','Group','Pathology','Split','Status'}
    if not required.issubset(df.columns) or df.Image.duplicated().any():
        raise ValueError('Invalid manifest or duplicate images.')
    if not df.Status.eq('included').all() or df.Group.eq('').any():
        raise ValueError('Manifest contains excluded rows or empty groups.')
    if df.groupby('Group').Split.nunique().max()!=1:
        raise ValueError('Group crosses splits.')
    if set(df.Split)!= {'train','val','test'} or set(zip(df.Source,df.Pathology))!=set(MIX):
        raise ValueError('Unexpected split/source/pathology.')
    if tuple((df.Source.eq('BUSBRA') & df.Split.eq(s)).sum() for s in ('train','val','test')) != (1311,284,280):
        raise ValueError('Original BUS-BRA split counts differ.')
    return df


def safe_path(root, name):
    p = (root / name).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError(f'Missing or invalid file: {name}')
    return p


class MultiDomainDataset(Dataset):
    def __init__(self,df,root,augment=False):
        self.rows = list(df.itertuples(index=False)); self.augment=augment
        self.paths=[(safe_path(root,r.Image),[safe_path(root,p) for p in json.loads(r.Masks)]) for r in self.rows]
        if any(not m for _,m in self.paths): raise ValueError('Missing masks')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; im,ma,original=read_pair(*self.paths[i])
        if original != (r.Pathology!='normal') or bool(ma.any())!=original:
            raise ValueError(f'Invalid mask: {r.Image}')
        if self.augment:
            im,ma=augment_pair(im,ma)
            # Photometric augmentation only on non-black pixels; masks unchanged.
            valid=im>0
            if valid.any() and torch.rand(()).item()<.6:
                gamma=.75+.60*torch.rand(()).item()
                brightness=.85+.30*torch.rand(()).item()
                contrast=.75+.60*torch.rand(()).item()
                x=im[valid]**gamma; mean=x.mean()
                im=im.copy(); im[valid]=np.clip(brightness*(mean+contrast*(x-mean)),0,1)
            if valid.any() and torch.rand(()).item()<.35:
                sigma=.04+.08*torch.rand(()).item()
                noise=torch.randn(im.shape).numpy()*sigma
                im=np.where(valid,np.clip(im*(1+noise),0,1),0)
        return torch.from_numpy(np.ascontiguousarray(im,dtype=np.float32))[None], torch.from_numpy(np.ascontiguousarray(ma,dtype=np.float32))[None], r.Source,r.Pathology


def loss_fn(logits, masks):
    logits=logits.float(); masks=masks.float()
    dims=(1,2,3)
    bce=nn.functional.binary_cross_entropy_with_logits(logits,masks,reduction='none').mean(dims)
    p=logits.sigmoid(); area=masks.sum(dims)
    dice=1-(2*(p*masks).sum(dims)+1e-6)/(p.sum(dims)+area+1e-6)
    # Empty masks use BCE only. Dice is averaged across positive samples only.
    positive=area>0
    return bce.mean()+(dice[positive].mean() if positive.any() else logits.sum()*0)
