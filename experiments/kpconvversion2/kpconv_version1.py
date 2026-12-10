import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class KPConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_points=15, radius=0.2):
        super().__init__()
        self.kernel_size = kernel_points
        self.radius = radius
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel_points = nn.Parameter(self._init_kernel_points(kernel_points, radius), requires_grad=False)
        self.weights = nn.Parameter(torch.empty(kernel_points, in_channels, out_channels))
        nn.init.kaiming_normal_(self.weights, mode='fan_out', nonlinearity='relu')
        self.sigma = nn.Parameter(torch.tensor(0.3))

    def _init_kernel_points(self, k, radius):
        points = [[0.0, 0.0, 0.0]]
        axes = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]
        for p in axes:
            if len(points) < k: points.append(p)
        rem = k - len(points)
        if rem > 0:
            i = torch.arange(0, rem, dtype=torch.float32)
            t = torch.acos(1 - 2 * i / rem)
            g = (3 - math.sqrt(5.0))
            p = torch.pi * g * i
            x = torch.sin(t) * torch.cos(p)
            y = torch.sin(t) * torch.sin(p)
            z = torch.cos(t)
            for a, b, c in zip(x, y, z): points.append([a.item(), b.item(), c.item()])
        return torch.tensor(points[:k], dtype=torch.float32) * radius

    def forward(self, query_pts, support_pts, features):
        B, N, _ = query_pts.shape
        _, M, _ = support_pts.shape
        k_neighbors = min(30, M)
        query_norm = torch.sum(query_pts**2, dim=2, keepdim=True)
        support_norm = torch.sum(support_pts**2, dim=2, keepdim=True)
        dp = torch.bmm(query_pts, support_pts.transpose(1, 2))
        dist2 = query_norm + support_norm.transpose(1, 2) - 2 * dp
        dist2 = torch.clamp(dist2, min=0.0)
        _, idx = torch.topk(dist2, k=k_neighbors, dim=-1, largest=False)
        b_idx = torch.arange(B, device=query_pts.device).view(B, 1, 1).expand(-1, N, k_neighbors)
        neigh_pts = support_pts[b_idx, idx]
        neigh_feats = features[b_idx, idx]
        rel_pos = neigh_pts - query_pts.unsqueeze(2)
        w = self._compute_kernel_weights(rel_pos)
        out = torch.zeros(B, N, self.out_channels, device=features.device)
        for k in range(self.kernel_size):
            wk = w[..., k].unsqueeze(-1)
            agg = torch.sum(wk * neigh_feats, dim=2) / torch.clamp(torch.sum(wk > 1e-6, dim=2), min=1).unsqueeze(-1)
            out += torch.matmul(agg, self.weights[k])
        return out

    def _compute_kernel_weights(self, rel_pos):
        B, N, k, _ = rel_pos.shape
        K = self.kernel_points.shape[0]
        rel = rel_pos.unsqueeze(-2)
        kern = self.kernel_points.view(1,1,1,K,3)
        d = torch.norm(rel - kern, dim=-1)
        w = torch.exp(-d**2 / (2 * self.sigma**2 + 1e-6))
        return w / (torch.sum(w, dim=-1, keepdim=True) + 1e-6)

class KPConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_rate=0.2):
        super().__init__()
        self.kpconv = KPConv(in_channels, out_channels)
        self.bn = nn.BatchNorm1d(out_channels)
        self.drop = nn.Dropout(dropout_rate)

    def forward(self, x, pts):
        x = self.kpconv(pts, pts, x)
        x = self.bn(x.transpose(1,2)).transpose(1,2)
        return self.drop(F.relu(x))

class KPConvSegmentation(nn.Module):
    def __init__(self, in_features=1, num_classes=6, dropout_rate=0.2):
        super().__init__()
        self.enc1 = KPConvBlock(in_features, 16, dropout_rate)
        self.enc2 = KPConvBlock(16, 32, dropout_rate)
        self.enc3 = KPConvBlock(32, 64, dropout_rate)
        self.enc4 = KPConvBlock(64, 128, dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(32, num_classes)
        )

    def forward(self, batch):
        x, pts = batch['features'], batch['points']
        x = self.enc1(x, pts)
        x = self.enc2(x, pts)
        x = self.enc3(x, pts)
        x = self.enc4(x, pts)
        B, N, C = x.shape
        return self.classifier(x.view(B*N, C)).view(B, N, -1)

class SegmentationLoss(nn.Module):
    def __init__(self, ignore_index=-1, class_weights=None, label_smoothing=0.1):
        super().__init__()
        self.loss = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=class_weights,
                                        label_smoothing=label_smoothing)

    def forward(self, preds, targets):
        return self.loss(preds.view(-1, preds.shape[-1]), targets.view(-1))
