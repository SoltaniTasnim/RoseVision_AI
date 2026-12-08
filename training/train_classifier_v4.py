"""V4 EfficientNet-B3, native 384 input. Validation-only guarded model/threshold selection.
May combine V4 heads with frozen V1/epoch1 baseline heads; no test access.
"""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from train_classifier_v3 import losses, evaluate, mine_training_normals, curves
from train_unet_v9_corrected import V9Dataset
from data import manifest, MANIFEST, MIX, SEED
from common import atomic_save
from selection import class_metrics

DIGEST='76540149507f6cb38bfe7cf3e0531d261c322b0a1590c6859828ce8906153af7'
KEYS=['Image','Group','Source','Pathology']
class BreastClassifierV4(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder=efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None)
        n=self.encoder.classifier[-1].in_features
        self.encoder.classifier=nn.Identity()
        self.presence=nn.Sequential(nn.Dropout(.4),nn.Linear(n,1))
        self.pathology=nn.Sequential(nn.Dropout(.4),nn.Linear(n,1))
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        f=self.encoder((x.expand(-1,3,-1,-1)-self.mean)/self.std)
        return self.presence(f).squeeze(1),self.pathology(f).squeeze(1)

class ClassificationDataset(V9Dataset):
    def __getitem__(self,i):
        x,y,_=super().__getitem__(i)
        return x,y,self.rows[i].Source,self.rows[i].Pathology

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path,obj): path.write_text(json.dumps(obj,indent=2,default=lambda x:x.item()),encoding='utf-8')

def sweep(frame,p0,m0,p4,m4):
    base=class_metrics(frame,p0,m0,.265,.25)
    bra=frame.Source.eq('BUSBRA').to_numpy(); busi=~bra
    normal=frame.Pathology.eq('normal').to_numpy(); mal=frame.Pathology.eq('malignant').to_numpy(); ben=~(normal|mal)
    # Vectorized threshold grids; allow each head to retain its reference independently.
    ts_p=np.unique(np.r_[np.arange(5,100,5)/100,.265]); ts_m=np.arange(5,100,5)/100
    rows=[]
    for wp in np.linspace(0,1,5):
      P=((1-wp)*p0+wp*p4)[None,:]>=ts_p[:,None]
      sens=P[:,busi&~normal].mean(1); spec=(~P[:,busi&normal]).mean(1); ba=(sens+spec)/2
      bs=P[:,bra].mean(1)
      for wm in np.linspace(0,1,5):
        M=((1-wm)*m0+wm*m4)[None,:]>=ts_m[:,None]
        rb=M[:,bra&mal].mean(1); ru=M[:,busi&mal].mean(1)
        bb=(rb+(~M[:,bra&ben]).mean(1))/2; bu=(ru+(~M[:,busi&ben]).mean(1))/2
        eb=P[:,bra&mal].astype(float)@M[:,bra&mal].astype(float).T/(bra&mal).sum()
        eu=P[:,busi&mal].astype(float)@M[:,busi&mal].astype(float).T/(busi&mal).sum()
        for i,t in enumerate(ts_p):
          for j,u in enumerate(ts_m):
            r=dict(presence_BA=ba[i],lesion_recall=sens[i],normal_specificity=spec[i],BRA_BA=bb[j],BUSI_BA=bu[j],BRA_malignant_recall=rb[j],BUSI_malignant_recall=ru[j],BRA_end_to_end_recall=eb[i,j],BUSI_end_to_end_recall=eu[i,j],score=(ba[i]+bb[j]+bu[j])/3)
            ok=all(r[k]>=v-1e-9 for k,v in base.items()) and bs[i]>=(p0[bra]>=.265).mean()-1e-9
            rows.append(dict(v4_presence_weight=float(wp),v4_malignancy_weight=float(wm),presence_threshold=float(t),malignant_threshold=float(u),**r,eligible=bool(ok)))
    return base,pd.DataFrame(rows).sort_values(['eligible','score','normal_specificity'],ascending=False)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--reference',type=Path,required=True); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--batch-size',type=int,default=4); a=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('Enable Kaggle GPU')
    if a.epochs<1 or a.batch_size<2: raise ValueError('Invalid training arguments')
    root=a.root.resolve(); out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Use a new empty output directory')
    if sha(root/MANIFEST)!=DIGEST: raise ValueError('Manifest mismatch')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    dev=torch.device('cuda'); df=manifest(root); tr=df.query("Split=='train'").reset_index(drop=True); va=df.query("Split=='val'").reset_index(drop=True)
    if (len(tr),len(va))!=(1843,403): raise ValueError('Wrong split')
    ref=va[KEYS].merge(pd.read_csv(a.reference),on=KEYS,validate='one_to_one',how='left'); p0=ref.Presence.to_numpy(); m0=ref.Malignant.to_numpy()
    if not np.isfinite(np.c_[p0,m0]).all(): raise ValueError('Reference predictions missing')
    base=class_metrics(va,p0,m0,.265,.25)
    if abs(base['score']-.8731887378607356)>1e-8: raise ValueError('Reference metrics mismatch')
    print('Reference:',base,flush=True)
    counts=tr.groupby(['Source','Pathology']).size(); weights=[MIX[(r.Source,r.Pathology)]/counts[(r.Source,r.Pathology)] for r in tr.itertuples(index=False)]
    sampler=WeightedRandomSampler(weights,len(tr),replacement=True,generator=torch.Generator().manual_seed(SEED)); base_weights=sampler.weights.clone()
    ni=torch.as_tensor(np.flatnonzero(tr.Pathology.eq('normal').to_numpy()),dtype=torch.long); nr=tr.iloc[ni.tolist()].reset_index(drop=True)
    kw=dict(batch_size=a.batch_size,pin_memory=True,num_workers=2)
    train=DataLoader(ClassificationDataset(tr,root,True),sampler=sampler,**kw); val=DataLoader(ClassificationDataset(va,root),shuffle=False,**kw); normals=DataLoader(ClassificationDataset(nr,root),shuffle=False,**kw)
    model=BreastClassifierV4(pretrained=True).to(dev)
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=3e-5),dict(params=list(model.presence.parameters())+list(model.pathology.parameters()),lr=3e-4)],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,min_lr=1e-6); scaler=torch.amp.GradScaler('cuda')
    best=base['score']; monitor=-1.; bad=0; hist=[]; selected=None
    print('V4 | EfficientNet-B3 | size 384 | validation-only selection',flush=True)
    for epoch in range(1,a.epochs+1):
        model.train()
        for mod in model.encoder.modules():
            if isinstance(mod,nn.BatchNorm2d): mod.eval()
        ps=ms=0.; n=0
        for i,(x,_,sources,labels) in enumerate(train,1):
            x=x.to(dev,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                p,m=model(x); lp,lm=losses(p,m,sources,labels); loss=lp+lm
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(opt); scaler.update()
            ps+=float(lp.detach())*len(x); ms+=float(lm.detach())*len(x); n+=len(x)
            if i%25==0 or i==len(train): print(f'V4 epoch {epoch}/{a.epochs} batch {i}/{len(train)} loss {float(loss.detach()):.4f}',flush=True)
        met,pred=evaluate(model,val,dev)
        if not np.array_equal(pred.Source,va.Source) or not np.array_equal(pred.Pathology,va.Pathology): raise ValueError('Validation order mismatch')
        raw=pd.concat([va[KEYS],pred[['Presence','MalignantGivenLesion']]],axis=1); raw.to_csv(out/f'validation_epoch_{epoch:02d}.csv',index=False)
        _,results=sweep(va,p0,m0,pred.Presence.to_numpy(),pred.MalignantGivenLesion.to_numpy()); results.to_csv(out/f'thresholds_epoch_{epoch:02d}.csv',index=False)
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; atomic_save(state,out/'last_classifier_v4.pt')
        candidates=results[results.eligible & (results.score>best+1e-9)]
        if len(candidates):
            selected=candidates.iloc[0].to_dict(); best=selected['score']; atomic_save(state,out/'best_classifier_v4.pt'); dump(out/'selected_config_v4.json',dict(epoch=epoch,architecture='BreastClassifierV4',input_size=384,method='TTA',manifest_sha256=DIGEST,reference_sha256=sha(a.reference),weights_sha256=sha(out/'best_classifier_v4.pt'),validation_metrics=selected,reference_metrics=base))
        mining=mine_training_normals(model,normals,nr,ni,base_weights,sampler,dev,out,epoch)
        hist.append(dict(epoch=epoch,train_presence_loss=ps/n,train_pathology_loss=ms/n,**met,**mining)); curves(hist,out)
        sched.step(met['score']); improved=met['score']>monitor+1e-4
        if improved: monitor=met['score']; bad=0
        else: bad+=1
        print(f'V4 epoch {epoch}: standalone score {met["score"]:.4f}, eligible {int(results.eligible.sum())}, best guarded score {best:.4f}, early stopping {bad}/5',flush=True)
        if bad>=5: break
    if selected is None: dump(out/'selected_config_v4.json',dict(selection='retain previous classifier',reference_metrics=base,manifest_sha256=DIGEST))
    print('SELECTED:',(out/'selected_config_v4.json').read_text(),'\nNo test images opened.',flush=True)
if __name__=='__main__': main()
