"""V8: shared ResNet18 encoder, segmentation and lesion-presence heads.
Uses V7 manifest and train/val data only. Test images are never opened.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ResNetUNet, atomic_save
from data import MultiDomainDataset, manifest, MANIFEST, MIX, SEED, loss_fn

GATES = (0., .10, .20, .35, .50, .65)
LAMBDA = .30
PATIENCE = 8

class MultiTaskUNet(ResNetUNet):
    def __init__(self):
        super().__init__(pretrained=False)
        self.detection = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                       nn.Linear(512, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 1))
    def forward(self, x):
        e0 = self.full_res(x)
        rgb = (x.repeat(1,3,1,1)-self.mean)/self.std
        e = self.encoder
        e1 = e.relu(e.bn1(e.conv1(rgb)))
        e2 = e.layer1(e.maxpool(e1)); e3 = e.layer2(e2); e4 = e.layer3(e3)
        features = e.layer4(e4)
        detection = self.detection(features).squeeze(1)
        x = self.dropout(features)
        x = self.dec4(x,e4); x = self.dec3(x,e3); x = self.dec2(x,e2)
        x = self.dec1(x,e1); x = self.dec0(x,e0)
        return self.output(x), detection


def joint_loss(seg, det, masks, sources):
    # Only BUSI has both normal and lesion labels. Avoid teaching the head
    # that every BUS-BRA acquisition is automatically a positive example.
    positive = masks.flatten(1).any(1).float()
    use = torch.tensor([s == 'BUSI' for s in sources], device=det.device)
    d = det.float()
    if use.any():
        y = positive[use]; logits = d[use]
        # Sampling probabilities BUSI lesion=.35, normal=.15; balance in expectation.
        w = torch.where(y > 0, 1., .35/.15)
        detection_loss = (nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none')*w).sum()/w.sum()
    else:
        detection_loss = d.sum()*0
    return loss_fn(seg,masks) + LAMBDA*detection_loss


def summarize(df, gate):
    # Gate only suppresses the entire mask; no changes to segmentation threshold .5.
    rejected = df.Presence < gate if gate > 0 else np.zeros(len(df),dtype=bool)
    dice = df.Dice.where(~rejected,0.)
    recall = df.Recall.where(~rejected,0.)
    missed = df.Miss | rejected
    detected = df.Detected & ~rejected
    lesion = df.Pathology.ne('normal'); normal = ~lesion
    out = {'gate':float(gate), 'normal_fpr':float(detected[normal].mean()),
           'lesion_dice':float(dice[lesion].mean()), 'lesion_recall':float(recall[lesion].mean())}
    for source,key in [('BUSBRA','bra'),('BUSI','busi')]:
        group = lesion & df.Source.eq(source)
        out[key+'_dice'] = float(dice[group].mean())
        out[key+'_recall'] = float(recall[group].mean())
        out[key+'_miss_count'] = int(missed[group].sum())
        for label in ('benign','malignant'):
            sub = group & df.Pathology.eq(label)
            out[key+'_'+label+'_dice'] = float(dice[sub].mean())
            out[key+'_'+label+'_recall'] = float(recall[sub].mean())
    out['score'] = .4*out['bra_dice']+.4*out['busi_dice']+.2*(1-out['normal_fpr'])
    return out


@torch.inference_mode()
def evaluate(model, loader, device, tta):
    model.eval(); rows=[]; losses=[]
    for x,y,sources,labels in loader:
        x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
        seg,det=model(x)
        losses.append((float(joint_loss(seg,det,y,sources)),len(x)))
        p=seg.sigmoid(); q=det.sigmoid()
        if tta:
            s2,d2=model(x.flip(3)); p=(p+s2.sigmoid().flip(3))/2; q=(q+d2.sigmoid())/2
        pred=p>=.5; target=y.bool(); dims=(1,2,3)
        tp=(pred&target).sum(dims); fp=(pred&~target).sum(dims); fn=(~pred&target).sum(dims)
        dice=(2*tp+1e-6)/(2*tp+fp+fn+1e-6); recall=tp/(tp+fn+1e-6)
        for j,(source,label) in enumerate(zip(sources,labels)):
            rows.append(dict(Source=source,Pathology=label,Dice=float(dice[j]),Recall=float(recall[j]),
                             Miss=bool(tp[j]==0),Detected=bool(pred[j].any()),Presence=float(q[j])))
    return pd.DataFrame(rows),sum(a*n for a,n in losses)/len(rows)


def eligible(candidate, reference, ungated):
    # Keep both sources within 2 points of V6 Dice, and malignant Dice/Recall
    # within 1 point. No extra entirely missed lesions relative to V6 OR ungated.
    for k in ('bra','busi'):
        if candidate[k+'_dice'] < reference[k+'_dice']-.02: return False
        for m in ('dice','recall'):
            if candidate[k+'_malignant_'+m] < reference[k+'_malignant_'+m]-.01: return False
        if candidate[k+'_miss_count'] > min(reference[k+'_miss_count'],ungated[k+'_miss_count']): return False
        if candidate[k+'_recall'] < ungated[k+'_recall']-.01: return False
    return True


def snapshot(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def save_config(out, best, epoch, digest):
    (out/'selected_config_v8.json').write_text(json.dumps({'epoch':epoch,'method':'TTA','threshold':.5,
         'presence_threshold':best['gate'],'manifest_sha256':digest,'metrics':best},indent=2),encoding='utf-8')


def plots(history,out):
    df=pd.DataFrame(history); df.to_csv(out/'training_history_v8.csv',index=False)
    fig,ax=plt.subplots(1,3,figsize=(16,5))
    for k in ('bra','busi'):
        ax[0].plot(df.epoch,df['train_'+k+'_dice'],label='Train '+k.upper())
        ax[0].plot(df.epoch,df['val_'+k+'_dice'],label='Val '+k.upper()+' (TTA, ungated)')
    ax[0].set_title('Segmentation Dice'); ax[1].plot(df.epoch,df.val_normal_fpr,label='Ungated')
    ax[1].plot(df.epoch,df.candidate_normal_fpr,label='Candidate'); ax[1].set_title('Normal false detections')
    ax[2].plot(df.epoch,df.val_score,label='Ungated'); ax[2].plot(df.epoch,df.candidate_score,label='Candidate')
    ax[2].plot(df.epoch,df.best_score,label='Best eligible'); ax[2].set_title('Selection score')
    for a in ax: a.grid(); a.legend(fontsize=8); a.set_xlabel('Epoch')
    fig.tight_layout(); fig.savefig(out/'learning_curves_v8.png',dpi=140); plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=30); parser.add_argument('--batch-size',type=int,default=8)
    args=parser.parse_args(); root=args.root.resolve(); out=args.output.resolve()
    if args.epochs<1 or args.batch_size<1: raise ValueError('Invalid epoch or batch size')
    if not torch.cuda.is_available(): raise RuntimeError('Enable GPU in Kaggle')
    out.mkdir(parents=True,exist_ok=True); device=torch.device('cuda')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    df=manifest(root); tr=df[df.Split=='train']; va=df[df.Split=='val']
    if (len(tr),len(va)) != (1843,403): raise ValueError('Unexpected V7 manifest counts')
    print(pd.crosstab([df.Source,df.Pathology],df.Split),flush=True)
    counts=tr.groupby(['Source','Pathology']).size(); gen=torch.Generator().manual_seed(SEED)
    weights=[MIX[(r.Source,r.Pathology)]/counts[(r.Source,r.Pathology)] for r in tr.itertuples(index=False)]
    loader=DataLoader(MultiDomainDataset(tr,root,True),batch_size=args.batch_size,
                      sampler=WeightedRandomSampler(weights,len(tr),replacement=True,generator=gen),pin_memory=True)
    train_eval=DataLoader(MultiDomainDataset(tr,root),batch_size=args.batch_size,pin_memory=True)
    val=DataLoader(MultiDomainDataset(va,root),batch_size=args.batch_size,pin_memory=True)
    model=MultiTaskUNet().to(device)
    enc=list(model.encoder.parameters()); head=list(model.detection.parameters()); ids={id(p) for p in enc+head}
    dec=[p for p in model.parameters() if id(p) not in ids]
    optim=torch.optim.AdamW([{'params':dec,'lr':1e-4},{'params':enc,'lr':2e-5},{'params':head,'lr':3e-4}],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='max',factor=.5,patience=3,threshold=.001,threshold_mode='abs',min_lr=1e-6)
    scaler=torch.amp.GradScaler('cuda'); digest=hashlib.sha256((root/MANIFEST).read_bytes()).hexdigest()
    cp_path=out/'checkpoint_unet_v8.pt'; best_path=out/'best_unet_v8.pt'
    if cp_path.exists():
        cp=torch.load(cp_path,map_location='cpu',weights_only=True)
        if cp['manifest_hash']!=digest or cp['batch_size']!=args.batch_size: raise ValueError('Manifest or batch size changed')
        model.load_state_dict(cp['model']); optim.load_state_dict(cp['optimizer']); sched.load_state_dict(cp['scheduler']); scaler.load_state_dict(cp['scaler'])
        reference,best,best_epoch,best_state,bad,history,start,anchor=(cp['reference'],cp['best'],cp['best_epoch'],cp['best_state'],cp['bad'],cp['history'],cp['epoch']+1,cp['anchor'])
        torch.set_rng_state(cp['rng']); torch.cuda.set_rng_state_all(cp['cuda_rng']); gen.set_state(cp['sampler_rng']); random.setstate(cp['python_rng'])
        atomic_save(best_state,best_path); save_config(out,best,best_epoch,digest); plots(history,out)
    else:
        if best_path.exists(): raise ValueError('Existing best weights without checkpoint; use a different output folder')
        missing,unexpected=model.load_state_dict(torch.load(root/'best_unet_v6.pt',map_location='cpu',weights_only=True),strict=False)
        if unexpected or set(missing)!={k for k in model.state_dict() if k.startswith('detection.')}: raise ValueError('Unexpected V6 weight mismatch')
        print('Epoch 0: V6 segmentation baseline; random detection head disabled',flush=True)
        t,tl=evaluate(model,train_eval,device,False); v,vl=evaluate(model,val,device,True)
        reference=summarize(v,0); best=reference.copy(); best_epoch=0; best_state=snapshot(model); bad=0; start=1; anchor=best['score']
        history=[dict(epoch=0,train_loss=tl,val_loss=vl,**{'train_'+k:x for k,x in summarize(t,0).items()},**{'val_'+k:x for k,x in reference.items()},**{'candidate_'+k:x for k,x in best.items()},best_score=best['score'],eligible=True)]
        atomic_save(best_state,best_path); save_config(out,best,0,digest); plots(history,out)
        print('V6 reference:',reference,flush=True)
    for epoch in range(start,args.epochs+1):
        if bad>=PATIENCE: break
        model.train()
        # Keep pretrained encoder BN running statistics stable across domains.
        for module in model.encoder.modules():
            if isinstance(module,nn.BatchNorm2d): module.eval()
        for i,(x,y,sources,_) in enumerate(loader,1):
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16): seg,det=model(x)
            loss=joint_loss(seg,det,y,sources); scaler.scale(loss).backward(); scaler.step(optim); scaler.update()
            if i%25==0 or i==len(loader): print(f'V8 epoch {epoch}/{args.epochs} | batch {i}/{len(loader)} | loss {loss.item():.4f}',flush=True)
        t,tl=evaluate(model,train_eval,device,False); v,vl=evaluate(model,val,device,True)
        ungated=summarize(v,0); candidates=[summarize(v,g) for g in GATES]
        ok=[c for c in candidates if eligible(c,reference,ungated)]
        candidate=max(ok,key=lambda c:c['score']) if ok else ungated
        if ok and candidate['score']>best['score']:
            best=candidate.copy(); best_epoch=epoch; best_state=snapshot(model)
            atomic_save(best_state,best_path); save_config(out,best,best_epoch,digest)
        if ok and candidate['score']>anchor+.001: anchor=candidate['score']; bad=0
        else: bad+=1
        # Scheduler follows ungated score, even if a candidate violates the selection guardrails.
        sched.step(ungated['score'])
        history.append(dict(epoch=epoch,train_loss=tl,val_loss=vl,**{'train_'+k:x for k,x in summarize(t,0).items()},**{'val_'+k:x for k,x in ungated.items()},**{'candidate_'+k:x for k,x in candidate.items()},best_score=best['score'],eligible=bool(ok)))
        pd.DataFrame([{**c,'eligible':eligible(c,reference,ungated)} for c in candidates]).to_csv(out/f'validation_gates_epoch_{epoch:02d}.csv',index=False)
        atomic_save(dict(epoch=epoch,model=model.state_dict(),optimizer=optim.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),reference=reference,best=best,best_epoch=best_epoch,best_state=best_state,bad=bad,history=history,anchor=anchor,manifest_hash=digest,batch_size=args.batch_size,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),sampler_rng=gen.get_state(),python_rng=random.getstate()),cp_path)
        atomic_save(snapshot(model),out/'last_unet_v8.pt'); plots(history,out)
        print(f'--- V8 EPOCH {epoch} ---',flush=True)
        print(f'Train BRA Dice: {history[-1]["train_bra_dice"]:.4f} | Train BUSI Dice: {history[-1]["train_busi_dice"]:.4f}')
        print(f'Val BRA Dice: {candidate["bra_dice"]:.4f} | Val BUSI Dice: {candidate["busi_dice"]:.4f} | Malignant BUSI Dice: {candidate["busi_malignant_dice"]:.4f}')
        print(f'Normal FPR: {candidate["normal_fpr"]:.4f} | Miss BRA/BUSI: {candidate["bra_miss_count"]}/{candidate["busi_miss_count"]} | Presence threshold: {candidate["gate"]:.2f}')
        print(f'Eligible: {bool(ok)} | Score: {candidate["score"]:.4f} | Best: {best["score"]:.4f} (epoch {best_epoch}) | Early stopping: {bad}/{PATIENCE}',flush=True)
    print('Best:',best,'epoch:',best_epoch,flush=True)
    if best_epoch==0: print('No eligible improvement: V6 segmentation fallback (gate disabled).',flush=True)
    print('Saved:',out,flush=True)

if __name__=='__main__': main()
