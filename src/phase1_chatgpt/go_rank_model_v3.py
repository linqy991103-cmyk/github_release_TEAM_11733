"""v3.0.0: temporal-convolution + board-history encoder with learned set pooling."""
import numpy as np
import torch
from torch import nn
import go_rank_features_v3 as features
import go_rank_v1 as v1

__version__ = '3.0.0'
EMBEDDING_DIMS = [12, 12, 8, 8, 16, 8, 4, 4, 4, 4, 4, 8]


def symmetry_tables():
    forward = np.tile(np.arange(363), (8, 1))
    for symmetry in range(8):
        for point in range(361):
            x, y = point // 19, point % 19
            if symmetry & 1:
                x = 18 - x
            if symmetry & 2:
                y = 18 - y
            if symmetry & 4:
                x, y = y, x
            forward[symmetry, point + 1] = x * 19 + y + 1
    inverse = np.argsort(forward[:, 1:362] - 1, axis=1)
    return torch.from_numpy(forward).long(), torch.from_numpy(inverse).long()


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Dropout(.10),
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False), nn.GroupNorm(8, width))

    def forward(self, x):
        return nn.functional.silu(x + self.layers(x))


class SpatialBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.GroupNorm(8, width))

    def forward(self, x):
        return nn.functional.silu(x + self.layers(x))


class RankSetModel(nn.Module):
    def __init__(self, mean=None, std=None):
        super().__init__()
        mean = np.zeros(v1.N_FEATURES, np.float32) if mean is None else mean
        std = np.ones(v1.N_FEATURES, np.float32) if std is None else std
        self.register_buffer('numeric_mean', torch.as_tensor(mean))
        self.register_buffer('numeric_std', torch.as_tensor(std))
        forward, inverse = symmetry_tables()
        self.register_buffer('coordinate_symmetry', forward)
        self.register_buffer('board_inverse_symmetry', inverse)
        self.register_buffer('unpack_index', torch.arange(361) // 4)
        self.register_buffer('unpack_shift', 2 * (torch.arange(361) % 4))
        self.embeddings = nn.ModuleList([nn.Embedding(size, dimension, padding_idx=0)
            for size, dimension in zip(features.ATTR_SIZES, EMBEDDING_DIMS)])
        self.position = nn.Embedding(features.MAX_MOVES, 8)
        self.temporal = nn.Sequential(nn.Conv1d(sum(EMBEDDING_DIMS) + 8, 64, 1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),
            *[TemporalBlock(64, dilation) for dilation in [1, 2, 4, 8]])
        self.spatial = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(),
            SpatialBlock(32), SpatialBlock(32), SpatialBlock(32), nn.Conv2d(32, 4, 1), nn.SiLU(), nn.Flatten(),
            nn.Linear(4 * 361, 128), nn.LayerNorm(128), nn.SiLU())
        self.numeric = nn.Sequential(nn.Linear(v1.N_FEATURES, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Dropout(.15), nn.Linear(128, 96), nn.SiLU())
        self.game_projection = nn.Sequential(nn.Linear(128 + 128 + 96, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(.15))
        self.game_classifier = nn.Linear(192, 10)
        self.query_classifier = nn.Sequential(nn.Linear(192 * 2 + 1, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Dropout(.30), nn.Linear(128, 10))

    def decode_boards(self, packed, symmetry):
        states = (packed.index_select(-1, self.unpack_index).long() >> self.unpack_shift) & 3
        inverse = self.board_inverse_symmetry[symmetry]
        states = states.gather(-1, inverse[:, None, :].expand(-1, 8, -1))
        return torch.stack((states == 1, states == 2), dim=2).reshape(-1, 16, 19, 19).float()

    def encode_games(self, sequence, boards, numeric, symmetry=None, augment=False):
        count = len(sequence)
        if symmetry is None:
            symmetry = torch.randint(8, (count,), device=sequence.device) if augment else torch.zeros(count, dtype=torch.long, device=sequence.device)
        elif isinstance(symmetry, int):
            symmetry = torch.full((count,), symmetry, dtype=torch.long, device=sequence.device)
        sequence = sequence.long()
        mask = sequence[:, :, 0] != 0
        embedded = []
        for i, embedding in enumerate(self.embeddings):
            value = sequence[:, :, i]
            if i in (0, 1):
                value = self.coordinate_symmetry[symmetry[:, None], value]
            embedded.append(embedding(value))
        position = self.position(torch.arange(features.MAX_MOVES, device=sequence.device)).expand(count, -1, -1)
        embedded.append(position)
        temporal = torch.cat(embedded, dim=-1).transpose(1, 2) * mask[:, None, :]
        temporal = self.temporal(temporal)
        mean = (temporal * mask[:, None, :]).sum(dim=-1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        maximum = temporal.masked_fill(~mask[:, None, :], -1e4).amax(dim=-1)
        temporal = torch.cat((mean, maximum), dim=1)
        spatial = self.spatial(self.decode_boards(boards, symmetry))
        numeric = self.numeric(((numeric - self.numeric_mean) / self.numeric_std).clamp(-8, 8))
        return self.game_projection(torch.cat((temporal, spatial, numeric), dim=1))

    def aggregate(self, embedding, query_index, num_queries):
        # Pool in float32 so variance remains stable under mixed precision.
        embedding = embedding.float()
        total = embedding.new_zeros(num_queries, 192).index_add(0, query_index, embedding)
        square = embedding.new_zeros(num_queries, 192).index_add(0, query_index, embedding.square())
        count = embedding.new_zeros(num_queries, 1).index_add(0, query_index, embedding.new_ones(len(embedding), 1))
        mean = total / count.clamp_min(1)
        std = (square / count.clamp_min(1) - mean.square()).clamp_min(1e-5).sqrt()
        return self.query_classifier(torch.cat((mean, std, count.log1p() / 3.), dim=1))

    def forward(self, sequence, boards, numeric, query_index, num_queries, augment=False):
        embedding = self.encode_games(sequence, boards, numeric, augment=augment)
        return self.aggregate(embedding, query_index, num_queries), self.game_classifier(embedding)
