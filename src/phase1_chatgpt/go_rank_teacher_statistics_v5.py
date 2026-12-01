"""v5.0.0: stage-conditioned likelihood ratios and bounded mistake statistics."""
import numpy as np

__version__ = '5.0.0'
EXTRA_NAMES = ['human_gap_weak', 'human_gap_strong', 'ratio_std', 'ratio_q25', 'ratio_q75', 'ratio_trimmed_mean',
    'positive_loss_mean', 'bounded_loss_10_mean', 'loss_gt2_fraction', 'loss_gt5_fraction', 'loss_gt10_fraction',
    'strong_gap_mean', 'strong_entropy_mean']
STAGE_STATS = ['present_fraction', 'likelihood_ratio', 'strong_logp', 'strong_gap', 'bounded_loss', 'loss_gt5_fraction']
EXTRA_NAMES += [f'{stage}_{stat}' for stage in ['opening_lt100', 'middle_100_199', 'late_ge200', 'close_abslead_lt10'] for stat in STAGE_STATS]


def summarize(game, human, strong, profiles):
    turns = np.asarray(game['plies'])
    weak = np.asarray([human[profiles[0], p] for p in turns])
    expert = np.asarray([human[profiles[-1], p] for p in turns])
    before = np.asarray([strong[p] for p in turns])
    after = np.asarray([strong[p+1] for p in turns])
    loss = (1. if game['color'] == 'B' else -1.) * (before[:, 3]-after[:, 3])
    ratio = weak[:, 0] - expert[:, 0]
    lo, hi = np.quantile(ratio, [.1, .9])
    clipped = np.clip(ratio, lo, hi)
    bounded_loss = np.clip(loss, 0, 10)
    values = [weak[:, 2].mean(), expert[:, 2].mean(), ratio.std(), np.quantile(ratio, .25),
        np.quantile(ratio, .75), clipped.mean(), np.maximum(loss, 0).mean(), bounded_loss.mean(),
        (loss > 2).mean(), (loss > 5).mean(), (loss > 10).mean(), before[:, 2].mean(), before[:, 1].mean()]
    masks = [turns < 100, (turns >= 100) & (turns < 200), turns >= 200, np.abs(before[:, 3]) < 10]
    for mask in masks:
        if not mask.any():
            values.extend([0.]*len(STAGE_STATS))
        else:
            values.extend([mask.mean(), ratio[mask].mean(), before[mask, 0].mean(), before[mask, 2].mean(),
                bounded_loss[mask].mean(), (loss[mask] > 5).mean()])
    result = np.asarray(values, np.float32)
    if result.shape != (len(EXTRA_NAMES),) or not np.isfinite(result).all():
        raise ValueError('Invalid stage-conditioned teacher statistics')
    return result
