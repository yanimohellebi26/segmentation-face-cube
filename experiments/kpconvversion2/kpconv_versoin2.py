import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleKPConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_neighbors=16):
        super().__init__()
        self.num_neighbors = num_neighbors
        self.mlp = nn.Sequential(
            nn.Linear(in_channels + 3, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
        self.attention = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, query_points, support_points, features):
        B, N, _ = query_points.shape
        _, M, C = features.shape
        k = min(self.num_neighbors, M)
        dists = torch.cdist(query_points, support_points)
        _, knn_idx = torch.topk(dists, k, dim=-1, largest=False)
        b_idx = torch.arange(B, device=query_points.device).view(B,1,1).expand(-1,N,k)
        neigh_pts = support_points[b_idx, knn_idx]
        neigh_feats = features[b_idx, knn_idx]
        rel_coords = neigh_pts - query_points.unsqueeze(2)
        attn = self.attention(rel_coords.view(-1,3)).view(B,N,k,1)
        attn = attn / (attn.sum(dim=2, keepdim=True) + 1e-8)
        combined = torch.cat([neigh_feats, rel_coords], dim=-1).view(-1, C+3)
        x = self.mlp(combined).view(B, N, k, -1)
        return torch.sum(attn * x, dim=2)

class SimpleKPConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.kpconv = SimpleKPConv(in_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, feats, pts):
        return self.dropout(self.kpconv(pts, pts, feats))

class SimpleSegmentationModel(nn.Module):
    def __init__(self, in_features=1, num_classes=6):
        super().__init__()
        self.block1 = SimpleKPConvBlock(in_features, 32)
        self.block2 = SimpleKPConvBlock(32, 64)
        self.block3 = SimpleKPConvBlock(64, 128)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, batch):
        x, pts = batch['features'], batch['points']
        x = self.block1(x, pts)
        x = self.block2(x, pts)
        x = self.block3(x, pts)
        return self.classifier(x)

class PointNetSimple(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, batch):
        pts, feats = batch['points'], batch['features']
        x = torch.cat([pts, feats], dim=-1)
        B, N, C = x.shape
        x = self.point_mlp(x.view(-1, C))
        return self.classifier(x).view(B, N, -1)

def test_models_on_batch():
    B, N = 2, 100
    batch = {
        'points': torch.randn(B, N, 3),
        'features': torch.ones(B, N, 1),
        'labels': torch.randint(0, 6, (B, N))
    }
    try: SimpleSegmentationModel()(batch)
    except Exception as e: print(f" SimpleKPConv: {e}")
    try: PointNetSimple()(batch)
    except Exception as e: print(f"PointNet: {e}")

if __name__ == "__main__":
    test_models_on_batch()
