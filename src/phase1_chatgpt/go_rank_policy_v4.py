"""v4.0.0: rank-conditional next-move distributions and observed-move features."""
import numpy as np
import torch
from torch import nn
from go_rank_model_v3 import symmetry_tables

__version__ = '4.0.0'
WIDTH = 48
BLOCKS = 4
FEATURES_PER_POSITION = 86


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return nn.functional.relu(x + self.layers(x))


class ConditionalPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        forward, inverse = symmetry_tables()
        self.register_buffer('coordinate_symmetry', forward)
        self.register_buffer('inverse_symmetry', inverse)
        self.register_buffer('unpack_index', torch.arange(361) // 4)
        self.register_buffer('unpack_shift', 2 * (torch.arange(361) % 4))
        grid = torch.stack(torch.meshgrid(torch.linspace(-1, 1, 19), torch.linspace(-1, 1, 19), indexing='ij'))
        self.register_buffer('xy', grid)
        self.backbone = nn.Sequential(nn.Conv2d(15, WIDTH, 3, padding=1, bias=False), nn.BatchNorm2d(WIDTH), nn.ReLU(),
                                      *[Residual(WIDTH) for _ in range(BLOCKS)])
        self.policy = nn.Sequential(nn.Conv2d(WIDTH, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(), nn.Conv2d(16, 10, 1))
        self.pass_policy = nn.Linear(WIDTH, 10)
        self.observed_embedding = nn.Sequential(nn.Linear(WIDTH * 3 + 10 + 1 + 4, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Dropout(.15), nn.Linear(128, 32), nn.LayerNorm(32), nn.ReLU())
        self.strength = nn.Linear(32, 10)

    def unpack(self, packed):
        return (packed.index_select(-1, self.unpack_index).long() >> self.unpack_shift) & 3

    def input_planes(self, boards, liberties, attributes, context, symmetry):
        board, liberty = self.unpack(boards), self.unpack(liberties)
        inverse = self.inverse_symmetry[symmetry]
        board, liberty = board.gather(1, inverse), liberty.gather(1, inverse)
        own, opponent = board == 1, board == 2
        channels = [own, opponent, board == 0, own & (liberty == 1), own & (liberty == 2),
                    opponent & (liberty == 1), opponent & (liberty == 2)]
        # Only past coordinates and current turn metadata enter the policy input.
        # attributes[:, 0] is the observed move and is intentionally excluded.
        for column in (1, 2):
            coordinate = self.coordinate_symmetry[symmetry, attributes[:, column].long()]
            valid = (coordinate >= 1) & (coordinate <= 361)
            plane = context.new_zeros(len(board), 361)
            plane.scatter_(1, (coordinate - 1).clamp(0, 360)[:, None], valid.float()[:, None])
            channels.append(plane)
        metadata = torch.cat((context, attributes[:, 3:5].float() / context.new_tensor([300., 160.])), dim=1).clamp(0, 3)
        planes = torch.stack(channels, dim=1).float().reshape(-1, 9, 19, 19)
        planes = torch.cat((planes, metadata[:, :, None, None].expand(-1, -1, 19, 19), self.xy[None].expand(len(board), -1, -1, -1)), dim=1)
        return planes, board, metadata

    def forward(self, boards, liberties, attributes, context, augment=False, symmetry=0):
        count = len(boards)
        if augment:
            transform = torch.randint(8, (count,), device=boards.device)
        elif isinstance(symmetry, int):
            transform = torch.full((count,), symmetry, dtype=torch.long, device=boards.device)
        else:
            transform = symmetry
        planes, board, metadata = self.input_planes(boards, liberties, attributes, context, transform)
        feature = self.backbone(planes)
        average, maximum = feature.mean(dim=(2, 3)), feature.amax(dim=(2, 3))
        point_logits = self.policy(feature).flatten(2)
        logits = torch.cat((point_logits, self.pass_policy(average)[:, :, None]), dim=2).float()
        occupied = torch.cat((board != 0, torch.zeros(count, 1, dtype=torch.bool, device=board.device)), dim=1)
        log_policy = logits.masked_fill(occupied[:, None, :], -1e4).log_softmax(dim=2)
        observed = self.coordinate_symmetry[transform, attributes[:, 0].long() + 1] - 1
        log_observed = log_policy.gather(2, observed[:, None, None].expand(-1, 10, 1)).squeeze(2)
        centered = log_observed - log_observed.mean(dim=1, keepdim=True)
        played_feature = feature.flatten(2).gather(2, observed.clamp_max(360)[:, None, None].expand(-1, WIDTH, 1)).squeeze(2)
        played_feature = torch.where((observed == 361)[:, None], average, played_feature)
        latent = self.observed_embedding(torch.cat((played_feature, average, maximum, centered, (observed == 361).float()[:, None], metadata), dim=1))
        strength_logits = self.strength(latent)
        gap = log_observed - log_policy.amax(dim=2)
        entropy = -(log_policy.exp() * log_policy).sum(dim=2)
        # Absolute surprisal and distribution entropy preserve move difficulty;
        # rank-centered likelihood alone would discard that useful information.
        quality = torch.cat((latent.float(), strength_logits.float().softmax(dim=1), centered, gap,
                             log_observed, entropy, metadata), dim=1)
        return log_policy, strength_logits, quality, observed
