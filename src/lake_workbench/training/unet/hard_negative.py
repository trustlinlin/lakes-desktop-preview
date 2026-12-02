"""Additional hard-negative supervision without changing positive-class weighting."""
import math


def hard_negative_objective(logits, mask, valid, pos_weight, coefficient=.1, fraction=.25):
    import torch
    import torch.nn.functional as F

    if not 0<fraction<=1 or coefficient<0:
        raise ValueError('Require fraction in (0,1] and nonnegative coefficient')
    eligible=valid.bool() & (mask!=255)
    target=(mask==1).to(logits.dtype)
    raw=F.binary_cross_entropy_with_logits(logits,target,pos_weight=pos_weight,reduction='none')
    base=raw[eligible].mean() if eligible.any() else logits.sum()*0
    tails=[];selected=0;negatives=0
    if coefficient:
        for i in range(len(logits)):
            # For label0, weighted BCE equals unweighted BCE, independently of pos_weight.
            values=raw[i][eligible[i] & (mask[i]==0)]
            negatives+=values.numel()
            if values.numel():
                k=max(1,math.ceil(values.numel()*fraction))
                tails.append(torch.topk(values,k,sorted=False).values.mean());selected+=k
    hard=torch.stack(tails).mean() if tails else logits.sum()*0
    return base+coefficient*hard,base,hard,dict(selected_negative_pixels=selected,candidate_negative_pixels=negatives)
