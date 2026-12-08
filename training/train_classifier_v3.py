"""Classifier V3: same training, save every epoch and select with guardrails.
Same architecture, loss, V6 initialization, split, scheduler and early stopping as original V3. Adds a separate guarded selection.
At each epoch score unaugmented training normals with TTA, then reweight their
sampling probabilities by 1+2*p_presence**2, normalized to preserve normal mass.
Validation is used for model selection only; no test images are opened.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import data as v7
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import resnet18
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import MultiDomainDataset, manifest, MANIFEST, MIX, SEED
from common import atomic_save


EXPECTED_MANIFEST = '76540149507f6cb38bfe7cf3e0531d261c322b0a1590c6859828ce8906153af7'
EXPERIMENT = 'classifier_v3_guarded_selection_v1'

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

def uniform(low, high):
    return low + (high - low) * torch.rand(()).item()



def hard_negative_factors(probabilities):
    """Bounded continuous weights; always preserve the category's total mass."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid training-normal presence scores')
    factors = 1.0 + 2.0 * p**2
    return factors / factors.mean()


@torch.inference_mode()
def mine_training_normals(model, normal_loader, normal_rows, normal_indices,
                          base_weights, sampler, device, out, epoch):
    model.eval()
    scores = []
    for x, _, sources, labels in normal_loader:
        if any(s != 'BUSI' or y != 'normal' for s, y in zip(sources, labels)):
            raise ValueError('Hard-negative loader must contain BUSI training normals only')
        x = x.to(device, non_blocking=True)
        p, _ = model(x)
        p_flip, _ = model(x.flip(3))
        scores.extend(((p.sigmoid() + p_flip.sigmoid()) / 2).cpu().tolist())
    p = np.asarray(scores, dtype=np.float64)
    if len(p) != len(normal_indices):
        raise RuntimeError('Hard-negative score count mismatch')
    factors = hard_negative_factors(p)
    updated = base_weights.clone()
    updated[normal_indices] *= torch.as_tensor(factors, dtype=updated.dtype)
    if not torch.isclose(updated.sum(), base_weights.sum(), rtol=1e-10, atol=1e-12):
        raise RuntimeError('Sampling mass changed unexpectedly')
    sampler.weights.copy_(updated)
    false_count = int((p >= .5).sum())
    pd.DataFrame(dict(Image=normal_rows.Image.to_numpy(), Group=normal_rows.Group.to_numpy(),
                      Presence=p, FalsePositive=p >= .5, RelativeWeight=factors,
                      SamplingWeight=updated[normal_indices].numpy())).to_csv(
                          out / f'train_hard_negatives_epoch_{epoch:02d}.csv', index=False)
    print(f'Training normals: {false_count}/{len(p)} false detections @0.50 | '
          f'mean presence {p.mean():.4f} | normal mass {updated[normal_indices].sum().item():.4f} | '
          f'hard-negative weights updated', flush=True)
    return dict(train_normal_false_count=false_count, train_normal_fpr=false_count/len(p),
                train_normal_mean_presence=float(p.mean()))


class BreastClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.register_buffer('mean', torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.presence = nn.Sequential(nn.Dropout(.3), nn.Linear(512,1))
        self.pathology = nn.Sequential(nn.Dropout(.3), nn.Linear(512,1))

    def forward(self, x):
        feat = self.encoder((x.repeat(1,3,1,1)-self.mean)/self.std)
        return self.presence(feat).squeeze(1), self.pathology(feat).squeeze(1)

    def initialize_v6(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.encoder.load_state_dict({k.removeprefix('encoder.'):v for k,v in state.items() if k.startswith('encoder.')},strict=True)


def losses(p, m, sources, labels):
    # Only BUSI has both presence labels. Both sources contribute to pathology.
    device=p.device
    use_p=torch.tensor([s=='BUSI' for s in sources],device=device,dtype=torch.bool)
    use_m=torch.tensor([s!='normal' for s in labels],device=device,dtype=torch.bool)
    y_p=use_m.float()
    y_m=torch.tensor([s=='malignant' for s in labels],device=device,dtype=torch.float32)
    # Balance expected class contribution under V7 sampling fractions.
    # This is not probability calibration; validate fixed decision threshold.
    def balanced(logit,y,mask,pos_weight,neg_weight):
        if not mask.any(): return logit.float().sum()*0
        a=logit[mask].float(); b=y[mask]
        w=torch.where(b>0,pos_weight,neg_weight)
        return (F.binary_cross_entropy_with_logits(a,b,reduction='none')*w).sum()/w.sum()
    return balanced(p,y_p,use_p,1.,.35/.15), balanced(m,y_m,use_m,.50/.35,1.)


def binary_metrics(y, score):
    y=np.asarray(y,dtype=bool); pred=np.asarray(score)>=.5
    tp=int((y&pred).sum()); tn=int((~y&~pred).sum()); fp=int((~y&pred).sum()); fn=int((y&~pred).sum())
    if not (tp+fn and tn+fp): raise ValueError('Validation group lacks one class.')
    sens=tp/(tp+fn); spec=tn/(tn+fp)
    return dict(sensitivity=sens,specificity=spec,balanced_accuracy=(sens+spec)/2,
                accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),f1=2*tp/max(1,2*tp+fp+fn),tp=tp,tn=tn,fp=fp,fn=fn)


@torch.inference_mode()
def evaluate(model,loader,device):
    model.eval(); rows=[]
    for i,(x,_,sources,labels) in enumerate(loader,1):
        x=x.to(device,non_blocking=True)
        p,m=model(x); p2,m2=model(x.flip(3))
        p=(p.sigmoid()+p2.sigmoid())/2; m=(m.sigmoid()+m2.sigmoid())/2
        for s,y,a,b in zip(sources,labels,p.cpu().tolist(),m.cpu().tolist()):
            rows.append(dict(Source=s,Pathology=y,Presence=a,MalignantGivenLesion=b,
                             Prediction='normal' if a<.5 else ('malignant' if b>=.5 else 'benign')))
    df=pd.DataFrame(rows); summary={}
    busi=df[df.Source=='BUSI']; lesion=df[df.Pathology!='normal']
    groups=[('presence_busi',busi,busi.Pathology!='normal','Presence')]
    for source,key in [('BUSBRA','bra'),('BUSI','busi')]:
        sub=lesion[lesion.Source==source]
        groups.append(('pathology_'+key,sub,sub.Pathology=='malignant','MalignantGivenLesion'))
    for key,sub,y,col in groups:
        summary.update({key+'_'+k:v for k,v in binary_metrics(y,sub[col]).items()})
    # Equal weight to three tasks/source groups, no automatic mask suppression.
    summary['score']=float(np.mean([summary[k+'_balanced_accuracy'] for k,_,_,_ in groups]))
    summary['busi_three_class_accuracy']=float((busi.Prediction==busi.Pathology).mean())
    summary['busi_end_to_end_malignant_recall']=float((busi[busi.Pathology=='malignant'].Prediction=='malignant').mean())
    return summary,df


def curves(history,out):
    df=pd.DataFrame(history); df.to_csv(out/'classification_history.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(13,4.5))
    for k in ('train_presence_loss','train_pathology_loss'): ax[0].plot(df.epoch,df[k],label=k)
    ax[0].set_title('Training losses (weighted, augmented batches)')
    for k in ('presence_busi_balanced_accuracy','pathology_bra_balanced_accuracy','pathology_busi_balanced_accuracy','score'):
        ax[1].plot(df.epoch,df[k],label=k)
    ax[1].set_title('Validation balanced accuracy')
    for a in ax: a.set_xlabel('Epoch'); a.grid(); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out/'classification_curves.png',dpi=150); plt.close(fig)


# Reference: selected V1/V3 ensemble on the same 403 validation images.
# Require at least one additional correctly recognized normal, with no
# degradation of the other displayed classification metrics.
FLOORS = dict(lesion_recall=94/98, normal_specificity=15/21,
              BRA_BA=(82/98+159/186)/2, BUSI_BA=(27/30+63/68)/2,
              BRA_malignant_recall=82/98, BUSI_malignant_recall=27/30,
              BRA_end_to_end_recall=82/98, BUSI_end_to_end_recall=25/30)


def guarded_sweep(pred, epoch):
    busi = pred.Source.eq('BUSI').to_numpy()
    bra = pred.Source.eq('BUSBRA').to_numpy()
    normal = pred.Pathology.eq('normal').to_numpy()
    mal = pred.Pathology.eq('malignant').to_numpy()
    benign = pred.Pathology.eq('benign').to_numpy()
    p = pred.Presence.to_numpy(); m = pred.MalignantGivenLesion.to_numpy()
    if (len(pred), (busi & normal).sum(), (busi & ~normal).sum(),
            (bra & mal).sum(), (bra & benign).sum(), (busi & mal).sum(),
            (busi & benign).sum()) != (403,21,98,98,186,30,68):
        raise ValueError('Unexpected validation groups')
    if not (np.isfinite(p).all() and np.isfinite(m).all()):
        raise ValueError('Non-finite predictions')
    rows = []
    for tp in np.arange(5,100,5)/100:
        pp = p >= tp
        sens = float(pp[busi & ~normal].mean())
        spec = float((~pp[busi & normal]).mean())
        for tm in np.arange(5,100,5)/100:
            mm = m >= tm
            rb = float(mm[bra & mal].mean()); ru = float(mm[busi & mal].mean())
            bb = (rb + float((~mm[bra & benign]).mean()))/2
            bu = (ru + float((~mm[busi & benign]).mean()))/2
            r = dict(epoch=epoch, presence_threshold=float(tp), malignant_threshold=float(tm),
                     lesion_recall=sens, normal_specificity=spec, presence_BA=(sens+spec)/2,
                     BRA_BA=bb, BUSI_BA=bu, BRA_malignant_recall=rb, BUSI_malignant_recall=ru,
                     BRA_end_to_end_recall=float((pp & mm)[bra & mal].mean()),
                     BUSI_end_to_end_recall=float((pp & mm)[busi & mal].mean()),
                     score=((sens+spec)/2+bb+bu)/3)
            r['eligible'] = all(r[k] >= v-1e-9 for k,v in FLOORS.items())
            rows.append(r)
    return pd.DataFrame(rows).sort_values(['eligible','normal_specificity','score'],ascending=False)


def save_guarded_epoch(pred, va, state, out, epoch, digest):
    if not (pred.Source.to_numpy() == va.Source.to_numpy()).all() or not (pred.Pathology.to_numpy() == va.Pathology.to_numpy()).all():
        raise ValueError('Validation order mismatch')
    folder = out/'epochs'; folder.mkdir(exist_ok=True)
    w = folder/f'classifier_epoch_{epoch:02d}.pt'
    atomic_save(state,w)
    raw = pred.copy(); raw.insert(0,'Image',va.Image.to_numpy()); raw.insert(1,'Group',va.Group.to_numpy())
    raw.to_csv(folder/f'validation_epoch_{epoch:02d}.csv',index=False)
    sweep = guarded_sweep(raw,epoch)
    sweep.to_csv(folder/f'thresholds_epoch_{epoch:02d}.csv',index=False)
    all_sweeps = pd.concat([pd.read_csv(f) for f in sorted(folder.glob('thresholds_epoch_*.csv'))],ignore_index=True)
    all_sweeps = all_sweeps.sort_values(['eligible','normal_specificity','score'],ascending=False)
    all_sweeps.to_csv(out/'all_epoch_thresholds.csv',index=False)
    ok = all_sweeps[all_sweeps.eligible]
    report = dict(reference='V1+V3 ensemble validation', floors=FLOORS, eligible_count=int(len(ok)),
                  selection='retain existing ensemble if no candidate meets all floors')
    if len(ok):
        import shutil
        r = ok.iloc[0].to_dict(); selected_epoch = int(r['epoch'])
        source = folder/f'classifier_epoch_{selected_epoch:02d}.pt'
        target = out/'best_guarded_classifier.pt'
        shutil.copy2(source,target)
        selected_pred = pd.read_csv(folder/f'validation_epoch_{selected_epoch:02d}.csv')
        selected_pred['Prediction'] = np.where(selected_pred.Presence < r['presence_threshold'], 'normal', np.where(selected_pred.MalignantGivenLesion >= r['malignant_threshold'],'malignant','benign'))
        selected_pred.to_csv(out/'best_guarded_validation_predictions.csv',index=False)
        report.update(epoch=selected_epoch, method='TTA', manifest_sha256=digest,
                      weights_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                      presence_threshold=r['presence_threshold'], malignant_threshold=r['malignant_threshold'],
                      validation_metrics=r)
    (out/'guarded_selection.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item()))
    print(f'Guarded selection | eligible this epoch: {int(sweep.eligible.sum())} | total eligible: {len(ok)}',flush=True)
    if len(ok):
        print('Best guarded:',report['validation_metrics'],flush=True)
    else:
        print('No improvement satisfying all constraints; retain existing ensemble.',flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--batch-size',type=int,default=8)
    args=ap.parse_args(); root=args.root.resolve(); out=args.output.resolve()
    if args.epochs<1 or args.batch_size<2: raise ValueError('Invalid epochs or batch size')
    if not torch.cuda.is_available(): raise RuntimeError('GPU unavailable; enable GPU in Kaggle.')
    device=torch.device('cuda'); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    out.mkdir(parents=True,exist_ok=True)
    v7.augment_pair = augment_pair
    df=manifest(root); tr=df[df.Split=='train'].reset_index(drop=True); va=df[df.Split=='val'].reset_index(drop=True); print(pd.crosstab([df.Source,df.Pathology],df.Split),flush=True)
    digest=hashlib.sha256((root/MANIFEST).read_bytes()).hexdigest()
    if digest != EXPECTED_MANIFEST or (len(tr),len(va)) != (1843,403): raise ValueError('Unexpected manifest or split: use original V7 dataset.')
    print('Classifier V3: original training + per-epoch guarded selection',flush=True)
    counts=tr.groupby(['Source','Pathology']).size()
    weights=[MIX[(r.Source,r.Pathology)]/counts[(r.Source,r.Pathology)] for r in tr.itertuples(index=False)]
    gen=torch.Generator().manual_seed(SEED)
    sampler=WeightedRandomSampler(weights,len(tr),replacement=True,generator=gen)
    base_weights=sampler.weights.clone()
    normal_indices=torch.as_tensor(np.flatnonzero(tr.Pathology.eq('normal').to_numpy()),dtype=torch.long)
    normal_rows=tr.iloc[normal_indices.tolist()].reset_index(drop=True)
    if len(normal_rows)!=91 or not normal_rows.Source.eq('BUSI').all(): raise ValueError('Unexpected training normals')
    normal_loader=DataLoader(MultiDomainDataset(normal_rows,root),batch_size=args.batch_size,shuffle=False,pin_memory=True,generator=torch.Generator().manual_seed(SEED+1))
    loader=DataLoader(MultiDomainDataset(tr,root,True),batch_size=args.batch_size,sampler=sampler,pin_memory=True)
    val=DataLoader(MultiDomainDataset(va,root),batch_size=args.batch_size,shuffle=False,pin_memory=True)
    model=BreastClassifier(); model.initialize_v6(root/'best_unet_v6.pt'); model.to(device)
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':5e-5},{'params':list(model.presence.parameters())+list(model.pathology.parameters()),'lr':3e-4}],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,threshold=.001,threshold_mode='abs',min_lr=1e-6)
    scaler=torch.amp.GradScaler('cuda'); best=-1.; best_epoch=0; bad=0; history=[]; start=1; cp=out/'checkpoint_classifier.pt'
    if cp.exists():
        c=torch.load(cp,map_location='cpu',weights_only=True)
        if c.get('experiment')!=EXPERIMENT or c['manifest_sha256']!=digest or c['batch_size']!=args.batch_size: raise ValueError('Resume requires V3 checkpoint, same manifest and batch size')
        sampler.weights.copy_(c['sampling_weights'])
        model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); sched.load_state_dict(c['scheduler']); scaler.load_state_dict(c['scaler']); gen.set_state(c['sampler_rng']); torch.set_rng_state(c['rng']); torch.cuda.set_rng_state_all(c['cuda_rng'])
        best,best_epoch,bad,history,start=c['best'],c['best_epoch'],c['bad'],c['history'],c['epoch']+1
        print('Resuming at epoch',start,flush=True)
    elif (out/'best_classifier.pt').exists(): raise ValueError('Output already contains weights without checkpoint; choose new output.')
    (out/'experiment_classifier_v3.json').write_text(json.dumps(dict(experiment=EXPERIMENT,seed=SEED,manifest_sha256=digest,normal_augmentation_fixed=True,hard_negative_formula='(1+2*p_presence**2)/mean',initialization='best_unet_v6.pt',normal_sampling_mass=float(base_weights[normal_indices].sum())),indent=2))
    if bad>=5:
        print('Early stopping already reached in saved checkpoint. Use a new output for a new run.',flush=True)
        return
    for epoch in range(start,args.epochs+1):
        model.train()
        # Small batches: keep the pretrained BatchNorm running statistics fixed.
        for mod in model.encoder.modules():
            if isinstance(mod,nn.BatchNorm2d): mod.eval()
        p_sum=m_sum=0.; n=0
        for i,(x,_,sources,labels) in enumerate(loader,1):
            x=x.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                p,m=model(x); lp,lm=losses(p,m,sources,labels); loss=lp+lm
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(opt); scaler.update()
            p_sum+=float(lp.detach())*len(x); m_sum+=float(lm.detach())*len(x); n+=len(x)
            if i%25==0 or i==len(loader): print(f'Classifier epoch {epoch}/{args.epochs} | batch {i}/{len(loader)} | loss {float(loss.detach()):.4f}',flush=True)
        metrics,pred=evaluate(model,val,device); score=metrics['score']; sched.step(score)
        mining=mine_training_normals(model,normal_loader,normal_rows,normal_indices,base_weights,sampler,device,out,epoch)
        history.append(dict(epoch=epoch,train_presence_loss=p_sum/n,train_pathology_loss=m_sum/n,**metrics,**mining))
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        save_guarded_epoch(pred,va,state,out,epoch,digest)
        if score>best+1e-8:
            best=score; best_epoch=epoch; bad=0
            atomic_save(state,out/'best_classifier.pt')
            pred.to_csv(out/'best_validation_predictions.csv',index=False)
            (out/'classifier_config.json').write_text(json.dumps(dict(epoch=epoch,experiment=EXPERIMENT,manifest_sha256=digest,weights_sha256=hashlib.sha256((out/'best_classifier.pt').read_bytes()).hexdigest(),method='TTA',presence_threshold=.5,pathology_threshold=.5,metrics=metrics),indent=2))
        else: bad+=1
        atomic_save(state,out/'last_classifier.pt')
        atomic_save(dict(experiment=EXPERIMENT,sampling_weights=sampler.weights.clone(),model=state,optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,bad=bad,history=history,batch_size=args.batch_size,manifest_sha256=digest,sampler_rng=gen.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),cp)
        curves(history,out)
        print(f'--- CLASSIFIER EPOCH {epoch} ---',flush=True)
        print(f"Presence BUSI balanced acc: {metrics['presence_busi_balanced_accuracy']:.4f} | lesion sensitivity: {metrics['presence_busi_sensitivity']:.4f} | normal specificity: {metrics['presence_busi_specificity']:.4f}",flush=True)
        print(f"Benign/malignant balanced acc BRA: {metrics['pathology_bra_balanced_accuracy']:.4f} | BUSI: {metrics['pathology_busi_balanced_accuracy']:.4f}",flush=True)
        print(f"Malignant recall BRA: {metrics['pathology_bra_sensitivity']:.4f} | BUSI: {metrics['pathology_busi_sensitivity']:.4f} | BUSI 3-class malignant recall: {metrics['busi_end_to_end_malignant_recall']:.4f}",flush=True)
        print(f'Score: {score:.4f} | Best: {best:.4f} (epoch {best_epoch}) | Early stopping: {bad}/5',flush=True)
        if bad>=5: break
    print('Best validation epoch:',best_epoch,'score:',best,'Saved:',out,flush=True)
    print('No test images opened.',flush=True)

if __name__=='__main__': main()
