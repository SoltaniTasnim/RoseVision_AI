"""Independent full-image classifier: presence + benign/malignant.
Reads V7 manifest, trains on train, selects on validation only. No test image opened.
Segmentation weights V6/V7 are never modified. Presence does not gate segmentation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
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


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--batch-size',type=int,default=8)
    args=ap.parse_args(); root=args.root.resolve(); out=args.output.resolve()
    if args.epochs<1 or args.batch_size<2: raise ValueError('Invalid epochs or batch size')
    if not torch.cuda.is_available(): raise RuntimeError('GPU unavailable; enable GPU in Kaggle.')
    device=torch.device('cuda'); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    out.mkdir(parents=True,exist_ok=True)
    df=manifest(root); tr=df[df.Split=='train']; va=df[df.Split=='val']; print(pd.crosstab([df.Source,df.Pathology],df.Split),flush=True)
    digest=hashlib.sha256((root/MANIFEST).read_bytes()).hexdigest()
    counts=tr.groupby(['Source','Pathology']).size()
    weights=[MIX[(r.Source,r.Pathology)]/counts[(r.Source,r.Pathology)] for r in tr.itertuples(index=False)]
    gen=torch.Generator().manual_seed(SEED)
    loader=DataLoader(MultiDomainDataset(tr,root,True),batch_size=args.batch_size,sampler=WeightedRandomSampler(weights,len(tr),replacement=True,generator=gen),pin_memory=True)
    val=DataLoader(MultiDomainDataset(va,root),batch_size=args.batch_size,shuffle=False,pin_memory=True)
    model=BreastClassifier(); model.initialize_v6(root/'best_unet_v6.pt'); model.to(device)
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':5e-5},{'params':list(model.presence.parameters())+list(model.pathology.parameters()),'lr':3e-4}],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,threshold=.001,threshold_mode='abs',min_lr=1e-6)
    scaler=torch.amp.GradScaler('cuda'); best=-1.; best_epoch=0; bad=0; history=[]; start=1; cp=out/'checkpoint_classifier.pt'
    if cp.exists():
        c=torch.load(cp,map_location='cpu',weights_only=True)
        if c['manifest_sha256']!=digest or c['batch_size']!=args.batch_size: raise ValueError('Resume requires same manifest and batch size')
        model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); sched.load_state_dict(c['scheduler']); scaler.load_state_dict(c['scaler']); gen.set_state(c['sampler_rng']); torch.set_rng_state(c['rng']); torch.cuda.set_rng_state_all(c['cuda_rng'])
        best,best_epoch,bad,history,start=c['best'],c['best_epoch'],c['bad'],c['history'],c['epoch']+1
        print('Resuming at epoch',start,flush=True)
    elif (out/'best_classifier.pt').exists(): raise ValueError('Output already contains weights without checkpoint; choose new output.')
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
        history.append(dict(epoch=epoch,train_presence_loss=p_sum/n,train_pathology_loss=m_sum/n,**metrics))
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if score>best+1e-8:
            best=score; best_epoch=epoch; bad=0
            atomic_save(state,out/'best_classifier.pt')
            pred.to_csv(out/'best_validation_predictions.csv',index=False)
            (out/'classifier_config.json').write_text(json.dumps(dict(epoch=epoch,manifest_sha256=digest,method='TTA',presence_threshold=.5,pathology_threshold=.5,metrics=metrics),indent=2))
        else: bad+=1
        atomic_save(state,out/'last_classifier.pt')
        atomic_save(dict(model=state,optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,bad=bad,history=history,batch_size=args.batch_size,manifest_sha256=digest,sampler_rng=gen.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),cp)
        curves(history,out)
        print(f'--- CLASSIFIER EPOCH {epoch} ---',flush=True)
        print(f"Presence BUSI balanced acc: {metrics['presence_busi_balanced_accuracy']:.4f} | lesion sensitivity: {metrics['presence_busi_sensitivity']:.4f} | normal specificity: {metrics['presence_busi_specificity']:.4f}",flush=True)
        print(f"Benign/malignant balanced acc BRA: {metrics['pathology_bra_balanced_accuracy']:.4f} | BUSI: {metrics['pathology_busi_balanced_accuracy']:.4f}",flush=True)
        print(f"Malignant recall BRA: {metrics['pathology_bra_sensitivity']:.4f} | BUSI: {metrics['pathology_busi_sensitivity']:.4f} | BUSI 3-class malignant recall: {metrics['busi_end_to_end_malignant_recall']:.4f}",flush=True)
        print(f'Score: {score:.4f} | Best: {best:.4f} (epoch {best_epoch}) | Early stopping: {bad}/5',flush=True)
        if bad>=5: break
    print('Best validation epoch:',best_epoch,'score:',best,'Saved:',out,flush=True)

if __name__=='__main__': main()
