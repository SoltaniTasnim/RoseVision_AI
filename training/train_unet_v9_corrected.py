"""V9 corrected: normal augmentation fix; optional training-only hard-negative sampling. Fixed train/validation only."""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from data import manifest, safe_path, MANIFEST
from common import uniform, atomic_save
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SIZE=384
SEED=42
DIGEST='76540149507f6cb38bfe7cf3e0531d261c322b0a1590c6859828ce8906153af7'
MIX={('BUSBRA','benign'):.25,('BUSBRA','malignant'):.25,('BUSI','benign'):.15,('BUSI','malignant'):.20,('BUSI','normal'):.15}
THRESHOLDS=(.35,.40,.45,.50,.55,.60,.65,.70)
# Frozen ensemble reference: validation metrics on the original 256 grid.
REF={'bra_dice':.8956314086304046,'bra_recall':.8881284637223343,'bra_miss_count':1,
     'bra_malignant_dice':.8760054834641382,'bra_malignant_recall':.8543071893804419,'bra_malignant_miss_count':1,
     'busi_dice':.7754273925172618,'busi_recall':.776507033518133,'busi_miss_count':6,
     'busi_malignant_dice':.6973512488801821,'busi_malignant_recall':.7064975698013666,'busi_malignant_miss_count':1,
     'small_lesion_dice':.8258599262260441,'small_lesion_miss_count':1,'normal_false_count':6,'score':.8112806633162094}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def augment_pair(image, mask):
    """Online augmentation. Image and mask share all geometric parameters."""
    if torch.rand(()).item() < 0.5:
        image = np.fliplr(image).copy()
        mask = np.fliplr(mask).copy()

    if torch.rand(()).item() < 0.5:
        angle = uniform(-10, 10)
        translation = (round(uniform(-8, 8)), round(uniform(-8, 8)))
        # Float images retain their continuous values; masks use nearest neighbor.
        im = Image.fromarray(image)
        ma = Image.fromarray(mask)
        transformed_image = np.asarray(im.rotate(
            angle, resample=Image.Resampling.BILINEAR,
            translate=translation, fillcolor=0), dtype=np.float32).copy()
        transformed_mask = (np.asarray(ma.rotate(
            angle, resample=Image.Resampling.NEAREST,
            translate=translation, fillcolor=0)) >= 0.5).astype(np.float32)
        # Avoid losing a substantial part of the annotated lesion at the border.
        original_area = mask.sum()
        transformed_area = transformed_mask.sum()
        if original_area == 0:
            if transformed_area == 0:
                image, mask = transformed_image, transformed_mask
        elif transformed_area > 0 and transformed_area >= 0.95 * original_area:
            image, mask = transformed_image, transformed_mask

    if torch.rand(()).item() < 0.5:
        brightness = uniform(0.9, 1.1)
        contrast = uniform(0.9, 1.1)
        valid = image > 0  # Keep black padding black.
        if valid.any():
            mean = image[valid].mean()
            image = np.where(valid, brightness * (mean + contrast * (image - mean)), 0)
            image = np.clip(image, 0, 1).astype(np.float32)

    return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.float32)

class V9Dataset(Dataset):
    def __init__(self, df, root, augment=False):
        self.rows=list(df.itertuples(index=False)); self.augment=augment
        self.paths=[(safe_path(root,r.Image),[safe_path(root,p) for p in json.loads(r.Masks)]) for r in self.rows]
        if any(not masks for _,masks in self.paths): raise ValueError('Missing masks')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; path,masks=self.paths[i]
        with Image.open(path) as f: image=f.convert('L')
        union=np.zeros((image.height,image.width),dtype=bool)
        for p in masks:
            with Image.open(p) as f:
                m=f.convert('L')
                if m.size!=image.size: raise ValueError(f'Mask size mismatch: {path}')
                union |= np.asarray(m)>=128
        positive=r.Pathology!='normal'
        if bool(union.any())!=positive: raise ValueError(f'Label/mask mismatch: {path}')
        mask=Image.fromarray(union.astype(np.uint8)*255)
        x=np.asarray(ImageOps.pad(image,(SIZE,SIZE),method=Image.Resampling.BILINEAR,color=0),dtype=np.float32)/255
        y=(np.asarray(ImageOps.pad(mask,(SIZE,SIZE),method=Image.Resampling.NEAREST,color=0))>=128).astype(np.float32)
        if bool(y.any())!=positive: raise ValueError(f'Lesion lost at {SIZE}: {path}')
        if self.augment:
            x,y=augment_pair(x,y)
            valid=x>0
            if valid.any() and torch.rand(()).item()<.5:
                gamma=.8+.4*torch.rand(()).item()
                x=x.copy(); x[valid]=x[valid]**gamma
            if valid.any() and torch.rand(()).item()<.25:
                noise=torch.randn(x.shape).numpy()*.05
                x=np.where(valid,np.clip(x*(1+noise),0,1),0)
            if bool(y.any())!=positive: raise ValueError('Augmentation removed lesion')
        # Exact legacy reference grid; never derive target by resizing 384 mask.
        ref=(np.asarray(ImageOps.pad(mask,(256,256),method=Image.Resampling.NEAREST,color=0))>=128).astype(np.float32) if not self.augment else y
        if bool(ref.any())!=positive: raise ValueError(f'Invalid reference: {path}')
        return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))[None],torch.from_numpy(np.ascontiguousarray(y))[None],torch.from_numpy(np.ascontiguousarray(ref))[None]

class Conv(nn.Sequential):
    def __init__(self,cin,cout):
        super().__init__(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(inplace=True),nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(inplace=True))

class EfficientUNetPP(nn.Module):
    """Five encoder scales (1/2 to 1/32), dense nested skip nodes, one full-resolution output."""
    def __init__(self,pretrained=False,encoder_weights=None):
        super().__init__()
        base=efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained and encoder_weights is None else None)
        if encoder_weights is not None:
            base.load_state_dict(torch.load(encoder_weights,map_location='cpu',weights_only=True),strict=True)
        self.encoder=base.features[:8]
        self.taps=(1,2,3,5,7)
        ch=(24,32,48,136,384); d=(24,32,48,80,128)
        self.project=nn.ModuleList([nn.Sequential(nn.Conv2d(c,k,1,bias=False),nn.BatchNorm2d(k),nn.SiLU(inplace=True)) for c,k in zip(ch,d)])
        self.nodes=nn.ModuleDict({f'{i}_{j}':Conv(j*d[i]+d[i+1],d[i]) for j in range(1,5) for i in range(5-j)})
        self.head=nn.Sequential(nn.Dropout2d(.10),nn.Conv2d(d[0],1,1))
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1),persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1),persistent=False)
    def forward(self,x):
        size=x.shape[-2:]; z=(x.expand(-1,3,-1,-1)-self.mean)/self.std; n={}; i=0
        for k,block in enumerate(self.encoder):
            z=block(z)
            if k in self.taps: n[i,0]=self.project[i](z); i+=1
        for j in range(1,5):
            for i in range(5-j):
                up=F.interpolate(n[i+1,j-1],size=n[i,0].shape[-2:],mode='bilinear',align_corners=False)
                n[i,j]=self.nodes[f'{i}_{j}'](torch.cat([n[i,k] for k in range(j)]+[up],1))
        return F.interpolate(self.head(n[0,4]),size=size,mode='bilinear',align_corners=False)

def loss_fn(logits,y):
    z=logits.float(); y=y.float(); p=z.sigmoid(); dims=(1,2,3)
    bce=F.binary_cross_entropy_with_logits(z,y)
    tp=(p*y).sum(dims); fp=(p*(1-y)).sum(dims); fn=((1-p)*y).sum(dims)
    t=1-(tp+1e-6)/(tp+.3*fp+.7*fn+1e-6)
    positive=y.sum(dims)>0
    return bce+(t[positive].mean() if positive.any() else z.sum()*0)

@torch.inference_mode()
def predict(model,x,amp=False):
    with torch.autocast(device_type=x.device.type,enabled=amp):
        a=model(x).float().sigmoid(); b=model(x.flip(3)).float().sigmoid().flip(3)
    return F.interpolate((a+b)/2,size=(256,256),mode='bilinear',align_corners=False)

def metrics(frame,tp,pred,true):
    lesion=frame.Pathology.ne('normal').to_numpy(); normal=~lesion
    dice=(2*tp+1e-6)/(pred+true+1e-6); recall=tp/(true+1e-6); miss=tp==0
    r={'normal_false_count':int((pred[normal]>0).sum()),'normal_fpr':float((pred[normal]>0).mean())}
    for source,key in [('BUSBRA','bra'),('BUSI','busi')]:
        g=lesion & frame.Source.eq(source).to_numpy()
        for suffix,sub in [('',g),('_malignant',g & frame.Pathology.eq('malignant').to_numpy())]:
            r[key+suffix+'_dice']=float(dice[sub].mean()); r[key+suffix+'_recall']=float(recall[sub].mean()); r[key+suffix+'_miss_count']=int(miss[sub].sum()); r[key+suffix+'_dice_below_050_count']=int((dice[sub]<.5).sum()); r[key+suffix+'_dice_below_050_rate']=float((dice[sub]<.5).mean())
    small=lesion & (true<=655)
    r['small_lesion_dice']=float(dice[small].mean()) if small.any() else 0.
    r['small_lesion_miss_count']=int(miss[small].sum())
    r['small_lesion_dice_below_050_count']=int((dice[small]<.5).sum())
    r['score']=.4*r['bra_dice']+.4*r['busi_dice']+.2*(1-r['normal_fpr'])
    return r

def eligible(r):
    return all(r[k]>=v-.01-1e-9 for k,v in REF.items() if k.endswith(('_dice','_recall'))) and all(r[k]<=v for k,v in REF.items() if k.endswith('_count')) and r['score']>REF['score']+1e-6

@torch.inference_mode()
def validate(model,loader,frame,device,amp):
    model.eval(); tp=[[] for _ in THRESHOLDS]; pr=[[] for _ in THRESHOLDS]; tr=[]; losses=[]
    for x,y,ref in loader:
        x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); ref=ref.to(device,non_blocking=True).bool()
        with torch.autocast(device_type=device.type,enabled=amp): z=model(x)
        losses.append((float(loss_fn(z,y)),len(x)))
        with torch.autocast(device_type=device.type,enabled=amp): flip=model(x.flip(3)).float().sigmoid().flip(3)
        prob=F.interpolate((z.float().sigmoid()+flip)/2,size=(256,256),mode='bilinear',align_corners=False)
        dims=(1,2,3); tr.extend(ref.sum(dims).cpu().numpy())
        for i,t in enumerate(THRESHOLDS):
            mask=prob>=t; tp[i].extend((mask&ref).sum(dims).cpu().numpy()); pr[i].extend(mask.sum(dims).cpu().numpy())
    if len(tr)!=len(frame): raise RuntimeError('Incomplete validation')
    rows=[]
    for i,t in enumerate(THRESHOLDS):
        r=metrics(frame,np.array(tp[i]),np.array(pr[i]),np.array(tr)); r['threshold']=t; r['eligible']=eligible(r); rows.append(r)
    return rows,sum(v*n for v,n in losses)/len(frame)

@torch.inference_mode()
def mine_training_normals(model, loader, sampler, normal_indices, base_weights, device, amp, epoch, out):
    """Training-only hard-negative sampling. Keep the normal stratum's total weight unchanged."""
    model.eval(); areas=[]
    for x, _, _ in loader:
        prob=predict(model,x.to(device,non_blocking=True),amp)
        areas.extend((prob>=.5).sum((1,2,3)).cpu().tolist())
    areas=np.asarray(areas,dtype=np.float64)
    if len(areas)!=len(normal_indices): raise RuntimeError('Hard-negative alignment mismatch')
    # Give up to twice the base multiplier to large false-positive masks, before normalization.
    factors=1+np.sqrt(areas/max(1.,areas.max()))
    factors/=factors.mean()
    weights=base_weights.clone()
    weights[normal_indices]*=torch.as_tensor(factors,dtype=weights.dtype)
    sampler.weights.copy_(weights)
    pd.DataFrame({'train_row':normal_indices,'false_positive_pixels':areas.astype(int),'relative_normal_weight':factors}).to_csv(out/f'train_hard_negatives_epoch_{epoch:02}.csv',index=False)
    print(f'Training normals: {(areas>0).sum()}/{len(areas)} false masks | hard-negative weights updated',flush=True)

def write_json(p,r):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(r,indent=2),encoding='utf-8'); tmp.replace(p)

def plots(hist,out):
    df=pd.DataFrame(hist); df.to_csv(out/'training_history_v9.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    ax[0].plot(df.epoch,df.train_loss,label='Train'); ax[0].plot(df.epoch,df.val_loss,label='Validation'); ax[0].set_title('BCE + Tversky')
    for k in ['bra_dice','busi_dice','busi_malignant_dice','normal_fpr']: ax[1].plot(df.epoch,df[k],label=k)
    ax[1].set_title('Validation @ threshold 0.50 (256 grid)')
    for a in ax: a.legend(); a.grid(); a.set_xlabel('Epoch')
    fig.tight_layout(); fig.savefig(out/'learning_curves_v9.png',dpi=140); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--epochs',type=int,default=50); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--workers',type=int,default=2); p.add_argument('--encoder-weights',type=Path); p.add_argument('--resume',type=Path); p.add_argument('--hard-negatives',action='store_true'); a=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('Enable GPU in Kaggle')
    if a.batch_size<2 or a.epochs<1 or a.workers<0: raise ValueError('Invalid training arguments')
    root=a.root.resolve(); out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True); device=torch.device('cuda'); amp=True
    if sha(root/MANIFEST)!=DIGEST: raise ValueError('Manifest hash mismatch; preserve original split')
    if (out/'checkpoint_unet_v9.pt').exists() and not a.resume: raise RuntimeError('Existing training: use --resume or a new output folder')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    df=manifest(root); tr=df.query("Split=='train'").reset_index(drop=True); va=df.query("Split=='val'").reset_index(drop=True)
    if (len(tr),len(va))!=(1843,403): raise ValueError('Unexpected split counts')
    print(pd.crosstab([df.Source,df.Pathology],df.Split),flush=True)
    counts=tr.groupby(['Source','Pathology']).size(); gen=torch.Generator().manual_seed(SEED)
    weights=[MIX[(r.Source,r.Pathology)]/counts[(r.Source,r.Pathology)] for r in tr.itertuples(index=False)]
    sampler=WeightedRandomSampler(weights,len(tr),replacement=True,generator=gen)
    kw=dict(batch_size=a.batch_size,num_workers=a.workers,pin_memory=True)
    train=DataLoader(V9Dataset(tr,root,True),sampler=sampler,**kw); val=DataLoader(V9Dataset(va,root),shuffle=False,**kw)
    base_weights=sampler.weights.clone()
    normal_indices=np.flatnonzero(tr.Pathology.eq('normal').to_numpy())
    normal_loader=DataLoader(V9Dataset(tr.iloc[normal_indices],root),shuffle=False,**kw) if a.hard_negatives else None
    print('Corrected normal augmentation | training-only hard negatives:',a.hard_negatives,flush=True)
    write_json(out/'experiment_v9_corrected.json',dict(normal_augmentation_fixed=True,hard_negatives=a.hard_negatives,seed=SEED))
    print('Loading EfficientNet-B3 ImageNet weights' if not a.resume else 'Loading V9 checkpoint',flush=True)
    model=EfficientUNetPP(pretrained=not bool(a.resume),encoder_weights=None if a.resume else a.encoder_weights).to(device)
    enc=list(model.encoder.parameters()); ids={id(q) for q in enc}; dec=[q for q in model.parameters() if id(q) not in ids]
    opt=torch.optim.AdamW([{'params':enc,'lr':3e-5},{'params':dec,'lr':3e-4}],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=4,min_lr=1e-6)
    scaler=torch.amp.GradScaler('cuda'); hist=[]; best_monitor=-1.; best_candidate=-1.; best_admissible=REF['score']; bad=0; start=1
    if a.resume:
        cp=torch.load(a.resume,map_location='cpu',weights_only=False)
        if cp.get('normal_augmentation_fixed') is not True or cp.get('hard_negatives')!=a.hard_negatives or cp['manifest_sha256']!=DIGEST or cp['batch_size']!=a.batch_size or a.resume.resolve().parent!=out: raise ValueError('Resume requires matching manifest, batch size and original output folder')
        sampler.weights.copy_(cp['sampling_weights']); model.load_state_dict(cp['model']); opt.load_state_dict(cp['optimizer']); sched.load_state_dict(cp['scheduler']); scaler.load_state_dict(cp['scaler'])
        hist=cp['history']; best_monitor=cp['best_monitor']; best_candidate=cp['best_candidate']; best_admissible=cp['best_admissible']; bad=cp['bad']; start=cp['epoch']+1
        torch.set_rng_state(cp['rng']); torch.cuda.set_rng_state_all(cp['cuda_rng']); gen.set_state(cp['sampler_rng']); random.setstate(cp['python_rng']); np.random.set_state(cp['numpy_rng'])
    print(f'Device: {torch.cuda.get_device_name(0)} | Parameters: {sum(p.numel() for p in model.parameters()):,} | Train: {len(tr)} | Val: {len(va)} | Size: {SIZE}',flush=True)
    for epoch in range(start,a.epochs+1):
        model.train(); total=0.; seen=0
        for i,(x,y,_) in enumerate(train,1):
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',enabled=amp): z=model(x)
            loss=loss_fn(z,y); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update()
            total+=float(loss.detach())*len(x); seen+=len(x)
            if i==1 or i%25==0 or i==len(train): print(f'V9 epoch {epoch}/{a.epochs} | batch {i}/{len(train)} | loss {total/seen:.4f}',flush=True)
        rows,vl=validate(model,val,va,device,amp); base=next(r for r in rows if r['threshold']==.5)
        # Independent early stopping: fixed-threshold lesion score, not eligibility.
        monitor=.4*base['bra_dice']+.4*base['busi_dice']+.2*base['busi_malignant_dice']
        sched.step(monitor)
        if monitor>best_monitor+.0001: best_monitor=monitor; bad=0
        else: bad+=1
        ranked=sorted(rows,key=lambda r:r['score'],reverse=True); top=ranked[0]
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if top['score']>best_candidate:
            best_candidate=top['score']; atomic_save(state,out/'best_unet_v9.pt')
            write_json(out/'best_candidate_v9.json',dict(epoch=epoch,architecture='EfficientUNetPP',input_size=SIZE,reference_size=256,method='TTA',manifest_sha256=DIGEST,metrics=top,weights_sha256=sha(out/'best_unet_v9.pt')))
        good=[r for r in ranked if r['eligible']]
        if good and good[0]['score']>best_admissible:
            best_admissible=good[0]['score']; atomic_save(state,out/'best_eligible_unet_v9.pt')
            write_json(out/'selected_config_v9.json',dict(epoch=epoch,architecture='EfficientUNetPP',input_size=SIZE,reference_size=256,method='TTA',manifest_sha256=DIGEST,metrics=good[0],weights_sha256=sha(out/'best_eligible_unet_v9.pt')))
        hist.append(dict(epoch=epoch,train_loss=total/seen,val_loss=vl,monitor=monitor,**base))
        pd.DataFrame(rows).to_csv(out/f'validation_thresholds_epoch_{epoch:02}.csv',index=False); plots(hist,out)
        atomic_save(state,out/'last_unet_v9.pt')
        if a.hard_negatives: mine_training_normals(model,normal_loader,sampler,normal_indices,base_weights,device,amp,epoch,out)
        atomic_save(dict(normal_augmentation_fixed=True,hard_negatives=a.hard_negatives,sampling_weights=sampler.weights.clone(),epoch=epoch,model=state,optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),history=hist,best_monitor=best_monitor,best_candidate=best_candidate,best_admissible=best_admissible,bad=bad,manifest_sha256=DIGEST,batch_size=a.batch_size,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),sampler_rng=gen.get_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state()),out/'checkpoint_unet_v9.pt')
        print(f'--- V9 EPOCH {epoch} ---\nVal @0.50 BRA Dice {base["bra_dice"]:.4f} | BUSI Dice {base["busi_dice"]:.4f} | BUSI malignant {base["busi_malignant_dice"]:.4f} | Normal FPR {base["normal_fpr"]:.4f} | Miss BRA/BUSI {base["bra_miss_count"]}/{base["busi_miss_count"]}\nBest candidate score {top["score"]:.4f} @ {top["threshold"]} | Eligible thresholds {len(good)} | Best eligible score {best_admissible:.4f} | Early stopping {bad}/12',flush=True)
        if bad>=12: break
    print('Best V9 candidate:',(out/'best_candidate_v9.json').read_text() if (out/'best_candidate_v9.json').exists() else 'none',flush=True)
    print('SELECTED:',(out/'selected_config_v9.json').read_text() if (out/'selected_config_v9.json').exists() else 'No admissible improvement; keep previous ensemble.',flush=True)
    print('Saved:',out,'\nNo test images opened.',flush=True)

if __name__=='__main__': main()
