"""v6.0.0: action-conditioned residual strength encoder with player-bag training.

The state-only policy trunk is initialized from our own v4. Development uses
only its development weights. Observed moves enter strength heads after policy
evaluation; there is no observed-action plane in the policy input.
"""
import torch
from torch import nn
import go_rank_policy_v4 as old

__version__ = '6.0.0'
LATENT = 128


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.SiLU())
        self.second = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width))
        # Start the new depth near an identity mapping.
        nn.init.zeros_(self.second[-1].weight)

    def forward(self, value):
        return nn.functional.silu(value + self.second(self.first(value)))


class StrengthEncoder(nn.Module):
    def __init__(self, width=96, blocks=6):
        super().__init__()
        self.width, self.blocks = width, blocks
        self.base = old.ConditionalPolicy()
        self.refine = nn.Sequential(nn.Conv2d(old.WIDTH, width, 1, bias=False), nn.BatchNorm2d(width), nn.SiLU(),
            *[Residual(width) for _ in range(blocks)])
        # Played-point, global average/max, old action embedding, ten policy
        # likelihoods/gaps/entropies, pass flag and four contextual scalars.
        self.action = nn.Sequential(nn.Linear(width*3+32+30+1+4, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Dropout(.1), nn.Linear(256, LATENT), nn.LayerNorm(LATENT), nn.SiLU())
        self.rank = nn.Linear(LATENT, 10)
        self.beta = nn.Linear(LATENT, 1)

    def initialize(self, checkpoint):
        value = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.base.load_state_dict(value['state_dict'])

    def forward(self, boards, liberties, attributes, context, augment=False, symmetry=0):
        count = len(boards)
        transform = torch.randint(8, (count,), device=boards.device) if augment else (
            torch.full((count,), symmetry, dtype=torch.long, device=boards.device) if isinstance(symmetry, int) else symmetry)
        planes, board, meta = self.base.input_planes(boards, liberties, attributes, context, transform)
        first = self.base.backbone(planes)
        mean, maximum = first.mean((2, 3)), first.amax((2, 3))
        logits = torch.cat((self.base.policy(first).flatten(2), self.base.pass_policy(mean)[:, :, None]), 2).float()
        occupied = torch.cat((board != 0, torch.zeros(count, 1, dtype=torch.bool, device=board.device)), 1)
        log_policy = logits.masked_fill(occupied[:, None], -1e4).log_softmax(2)
        observed = self.base.coordinate_symmetry[transform, attributes[:, 0].long()+1]-1
        logp = log_policy.gather(2, observed[:, None, None].expand(-1, 10, 1)).squeeze(2)
        centered = logp-logp.mean(1, keepdim=True)
        played = first.flatten(2).gather(2, observed.clamp_max(360)[:, None, None].expand(-1, old.WIDTH, 1)).squeeze(2)
        played = torch.where((observed == 361)[:, None], mean, played)
        old_action = self.base.observed_embedding(torch.cat((played, mean, maximum, centered,
            (observed == 361).float()[:, None], meta), 1))
        feature = self.refine(first)
        average, max_value = feature.mean((2, 3)), feature.amax((2, 3))
        chosen = feature.flatten(2).gather(2, observed.clamp_max(360)[:, None, None].expand(-1, self.width, 1)).squeeze(2)
        chosen = torch.where((observed == 361)[:, None], average, chosen)
        gap = logp-log_policy.amax(2)
        entropy = -(log_policy.exp()*log_policy).sum(2)
        latent = self.action(torch.cat((chosen, average, max_value, old_action, logp, gap, entropy,
            (observed == 361).float()[:, None], meta), 1))
        return latent, self.rank(latent).float(), self.beta(latent).squeeze(1).float(), log_policy, observed

    def game_features(self, *args, symmetry=0):
        latent, logits, beta, policy, observed = self(*args, symmetry=symmetry)
        logp = policy.gather(2, observed[:, None, None].expand(-1, 10, 1)).squeeze(2)
        return torch.cat((latent.float(), logits.softmax(1), beta[:, None], logp), 1)


FEATURES_PER_POSITION = LATENT+10+1+10


def objective(model, outputs, truth, bags, per_bag):
    latent, logits, beta, policy, observed = outputs
    bag_latent = latent.reshape(bags, per_bag, LATENT).mean(1)
    bag_logits = model.rank(bag_latent).float()
    target = truth[::per_bag]
    if not torch.equal(truth, target.repeat_interleave(per_bag)):
        raise ValueError('A player bag contains mixed rank labels')
    bag_loss = nn.functional.cross_entropy(bag_logits, target, label_smoothing=.02)
    local_loss = nn.functional.cross_entropy(logits, truth, label_smoothing=.02)
    cumulative = bag_logits.softmax(1).cumsum(1)[:, :-1]
    ordinal = (cumulative-(target[:, None] <= torch.arange(9, device=truth.device)[None]).float()).square().mean()
    bag_beta = beta.reshape(bags, per_bag).mean(1)
    difference = target[:, None]-target[None]
    valid = difference > 0
    distance = bag_beta[:, None]-bag_beta[None]
    ranking = nn.functional.softplus(.25*difference[valid].float()-distance[valid]).mean() if valid.any() else beta.sum()*0
    selected = policy[torch.arange(len(truth), device=truth.device), truth, observed]
    policy_loss = -selected.mean()
    total = bag_loss + .25*local_loss + .4*ordinal + .15*ranking + .05*policy_loss
    return total, {'bag_ce': bag_loss, 'local_ce': local_loss, 'ordinal': ordinal, 'ranking': ranking, 'policy': policy_loss}
