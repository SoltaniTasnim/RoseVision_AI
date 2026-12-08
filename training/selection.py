"""Original validation-only classifier selection metrics."""
import numpy as np

def class_metrics(frame, p, m, tp, tm):
    busi=frame.Source.eq('BUSI').to_numpy(); bra=~busi
    normal=frame.Pathology.eq('normal').to_numpy()
    mal=frame.Pathology.eq('malignant').to_numpy(); benign=~(normal|mal)
    pp=p>=tp; mm=m>=tm
    sens=float(pp[busi&~normal].mean()); spec=float((~pp[busi&normal]).mean())
    rb=float(mm[bra&mal].mean()); ru=float(mm[busi&mal].mean())
    bb=(rb+float((~mm[bra&benign]).mean()))/2
    bu=(ru+float((~mm[busi&benign]).mean()))/2
    return dict(presence_BA=(sens+spec)/2, lesion_recall=sens, normal_specificity=spec,
                BRA_BA=bb,BUSI_BA=bu,BRA_malignant_recall=rb,BUSI_malignant_recall=ru,
                BRA_end_to_end_recall=float((pp&mm)[bra&mal].mean()),
                BUSI_end_to_end_recall=float((pp&mm)[busi&mal].mean()),
                score=((sens+spec)/2+bb+bu)/3)
