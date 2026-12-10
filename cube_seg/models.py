"""Modèles de segmentation point par point : PointNet (avec T-Net) et KPConv simplifié.

Entrée : ``(B, N, 3)`` ; sortie : logits ``(B, N, num_classes)``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TNet(nn.Module):
    """Réseau d'alignement de PointNet : prédit une matrice k×k appliquée à l'entrée."""

    def __init__(self, k: int = 3, global_dim: int = 1024, dropout: float = 0.2) -> None:
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv1d(k, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, global_dim, 1), nn.BatchNorm1d(global_dim), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(global_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, k * k),
        )
        # Départ à l'identité : la transformation apprise est un écart à l'identité.
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x : (B, k, N)
        feat = self.conv(x).max(dim=2).values
        delta = self.fc(feat).view(-1, self.k, self.k)
        return delta + torch.eye(self.k, device=x.device)


class PointNetSeg(nn.Module):
    """PointNet de segmentation (Qi et al., 2017) : T-Net d'entrée, caractéristiques
    locales (64) concaténées à une caractéristique globale (max-pooling), tête MLP
    partagée. Reprend ``BalancedPointNetSeg`` de ``experiments/pointnet/entrainement2.py``.
    """

    def __init__(self, num_classes: int = 6, global_dim: int = 1024, dropout: float = 0.2) -> None:
        super().__init__()
        self.tnet = TNet(3, global_dim, dropout)
        self.local = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU())
        self.glob = nn.Sequential(
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, global_dim, 1), nn.BatchNorm1d(global_dim),
        )
        self.head = nn.Sequential(
            nn.Conv1d(64 + global_dim, 512, 1), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(512, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        n = points.shape[1]
        x = points.transpose(1, 2)  # (B, 3, N)
        x = torch.bmm(self.tnet(x), x)
        local = self.local(x)
        glob = self.glob(local).max(dim=2, keepdim=True).values.expand(-1, -1, n)
        return self.head(torch.cat([local, glob], dim=1)).transpose(1, 2)


def _kernel_points(k: int, radius: float) -> torch.Tensor:
    """Centre + 6 directions des axes + spirale de Fibonacci, comme dans
    ``experiments/kpconvversion2/kpconv_version1.py``."""
    pts = [[0.0, 0.0, 0.0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]][:k]
    rest = k - len(pts)
    for i in range(rest):
        t = math.acos(1 - 2 * i / rest)
        p = math.pi * (3 - math.sqrt(5.0)) * i
        pts.append([math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)])
    return torch.tensor(pts, dtype=torch.float32) * radius


class KPConv(nn.Module):
    """Convolution à points noyaux (Thomas et al., 2019), version simplifiée :
    voisinage des k plus proches voisins, influence gaussienne de chaque point noyau
    rigide, une matrice de poids par point noyau."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 15, radius: float = 0.2) -> None:
        super().__init__()
        self.register_buffer("kernel", _kernel_points(kernel_size, radius))
        self.weights = nn.Parameter(torch.empty(kernel_size, in_ch, out_ch))
        nn.init.kaiming_normal_(self.weights, mode="fan_out", nonlinearity="relu")
        self.sigma = nn.Parameter(torch.tensor(0.3))

    def forward(self, rel_pos: torch.Tensor, neigh_feats: torch.Tensor) -> torch.Tensor:
        # rel_pos : (B, N, k, 3) ; neigh_feats : (B, N, k, C)
        d2 = (rel_pos.unsqueeze(-2) - self.kernel).pow(2).sum(-1)  # (B, N, k, K)
        w = torch.exp(-d2 / (2 * self.sigma**2 + 1e-6))
        w = w / (w.sum(-1, keepdim=True) + 1e-6)
        agg = torch.einsum("bnjk,bnjc->bnkc", w, neigh_feats) / rel_pos.shape[2]
        return torch.einsum("bnkc,kco->bno", agg, self.weights)


class KPConvSeg(nn.Module):
    """Quatre blocs KPConv (16 → 32 → 64 → 128) sur un voisinage kNN fixe, puis MLP.

    Différence avec le code d'origine : les caractéristiques d'entrée sont les
    coordonnées (x, y, z) au lieu d'une constante, sans quoi le réseau ne voit que
    des positions relatives et ne peut pas distinguer une face de la face opposée.
    """

    def __init__(self, num_classes: int = 6, k: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        self.k = k
        widths = [3, 16, 32, 64, 128]
        self.convs = nn.ModuleList(KPConv(a, b) for a, b in zip(widths[:-1], widths[1:], strict=True))
        self.norms = nn.ModuleList(nn.BatchNorm1d(b) for b in widths[1:])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, num_classes)
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        b, n, _ = points.shape
        k = min(self.k, n)
        idx = torch.cdist(points, points).topk(k, dim=-1, largest=False).indices  # (B, N, k)
        batch = torch.arange(b, device=points.device).view(b, 1, 1)
        rel_pos = points[batch, idx] - points.unsqueeze(2)
        x = points
        for conv, norm in zip(self.convs, self.norms, strict=True):
            x = conv(rel_pos, x[batch, idx])
            x = self.drop(F.relu(norm(x.transpose(1, 2)).transpose(1, 2)))
        return self.head(x)


MODELS = {"pointnet": PointNetSeg, "kpconv": KPConvSeg}


def build_model(name: str, num_classes: int = 6) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"modèle inconnu : {name!r} (attendu : {sorted(MODELS)})")
    return MODELS[name](num_classes=num_classes)
