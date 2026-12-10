import torch
import torch.nn as nn
import torch.nn.functional as F

class WorkingKPConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_neighbors=20):
        super().__init__()
        self.num_neighbors = num_neighbors
        self.point_mlp = nn.Sequential(
            nn.Linear(in_channels + 3, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, out_channels)
        )
        self.attention = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, query, support, feats):
        B, N, _ = query.shape
        _, M, C = feats.shape
        k = min(self.num_neighbors, M)
        dist = torch.cdist(query, support)
        _, knn_idx = torch.topk(dist, k, dim=-1, largest=False)
        b_idx = torch.arange(B, device=query.device).view(B, 1, 1).expand(-1, N, k)
        neigh_pts = support[b_idx, knn_idx]
        neigh_feats = feats[b_idx, knn_idx]
        rel_pos = neigh_pts - query.unsqueeze(2)
        attn = self.attention(rel_pos.view(-1, 3)).view(B, N, k, 1)
        attn = F.softmax(attn.squeeze(-1), dim=-1).unsqueeze(-1)
        concat = torch.cat([neigh_feats, rel_pos], dim=-1).view(-1, C + 3)
        out = self.point_mlp(concat).view(B, N, k, -1)
        return torch.sum(attn * out, dim=2)

class WorkingKPConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.kpconv = WorkingKPConv(in_channels, out_channels)
        self.norm = nn.BatchNorm1d(out_channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pts):
        x = self.kpconv(pts, pts, x)
        B, N, C = x.shape
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return self.drop(F.relu(x))

class WorkingSegmentationModel(nn.Module):
    def __init__(self, in_features=1, num_classes=6, dropout=0.1):
        super().__init__()
        self.block1 = WorkingKPConvBlock(in_features, 32, dropout)
        self.block2 = WorkingKPConvBlock(32, 64, dropout)
        self.block3 = WorkingKPConvBlock(64, 128, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, num_classes)
        )

    def forward(self, batch):
        x, pts = batch['features'], batch['points']
        x = self.block1(x, pts)
        x = self.block2(x, pts)
        x = self.block3(x, pts)
        B, N, C = x.shape
        return self.classifier(x.view(-1, C)).view(B, N, -1)

def test_working_model():
    B, N = 2, 1000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = {
        'points': torch.randn(B, N, 3).to(device),
        'features': torch.ones(B, N, 1).to(device),
        'labels': torch.randint(0, 6, (B, N)).to(device)
    }
    model = WorkingSegmentationModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):
        model.train()
        out = model(batch)
        loss = criterion(out.view(-1, 6), batch['labels'].view(-1))
        loss.backward()
        optim.step()
        optim.zero_grad()
        acc = (out.argmax(dim=2) == batch['labels']).float().mean().item()
        print(f"Epoch {epoch+1}: Loss={loss.item():.4f}, Acc={acc:.2%}")

if __name__ == "__main__":
    test_working_model()
