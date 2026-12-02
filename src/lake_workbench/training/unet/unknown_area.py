"""Experimental soft foreground-area prior on valid unlabeled pixels only."""
from __future__ import annotations


def unknown_area_objective(logits, mask, valid, pos_weight, coefficient):
    import torch
    import torch.nn.functional as F

    if coefficient < 0:
        raise ValueError("Area coefficient must be nonnegative")
    known = valid.bool() & ((mask == 0) | (mask == 1))
    unknown = valid.bool() & (mask == 255)
    raw = F.binary_cross_entropy_with_logits(
        logits, (mask == 1).float(), pos_weight=pos_weight, reduction="none"
    )
    zero = logits.sum() * 0
    supervised = raw[known].mean() if known.any() else zero
    area = logits.sigmoid()[unknown].mean() if unknown.any() else zero
    return supervised + coefficient * area, supervised, area


def run_epoch(model, loader, device, optimizer, pos_weight, threshold=.5,
              cancel_event=None, release_mps_cache=False, area_coefficient=.01):
    import torch
    from lake_workbench.training.unet.engine import metrics_from_totals

    training = optimizer is not None
    model.train(training)
    totals = dict(loss=0., valid=0, tp=0, fp=0, fn=0)
    unknown_count = unknown_hard = 0
    unknown_soft = objective_sum = 0.
    steps = 0
    for batch in loader:
        if cancel_event is not None and cancel_event.is_set():
            raise KeyboardInterrupt("Training cancelled")
        image = batch['image'].to(device)
        mask = batch['mask'].to(device)
        valid = batch['valid'].to(device).bool()
        known = valid & (mask != 255)
        unknown = valid & (mask == 255)
        with torch.set_grad_enabled(training):
            logits = model(image).squeeze(1)
            objective, supervised, area = unknown_area_objective(
                logits, mask, valid, pos_weight, area_coefficient if training else 0.)
            if training:
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
        with torch.no_grad():
            probability = logits.sigmoid()
            pred = probability >= threshold
            water = mask == 1
            n = int(known.sum().item())
            totals['loss'] += supervised.item() * n
            totals['valid'] += n
            totals['tp'] += int((pred & water & known).sum().item())
            totals['fp'] += int((pred & ~water & known).sum().item())
            totals['fn'] += int((~pred & water & known).sum().item())
            unknown_count += int(unknown.sum().item())
            unknown_hard += int((pred & unknown).sum().item())
            unknown_soft += float(probability[unknown].sum().item())
            objective_sum += objective.item()
            steps += 1
        if release_mps_cache and device.type == 'mps':
            del image, mask, valid, known, unknown, logits, objective, supervised, area, probability, pred, water
            torch.mps.empty_cache()
    return dict(metrics_from_totals(totals),
                optimization_loss_batch_mean=objective_sum/max(1, steps),
                area_coefficient=area_coefficient if training else 0.,
                unknown_pixels=unknown_count, unknown_predicted_pixels=unknown_hard,
                unknown_mean_probability=unknown_soft/max(1, unknown_count),
                unknown_predicted_fraction=unknown_hard/max(1, unknown_count),
                loss_definition='loss is supervised weighted BCE only; area prior is training-only')
