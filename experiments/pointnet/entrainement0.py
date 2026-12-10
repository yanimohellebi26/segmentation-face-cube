import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from CubeDataset import CubeDataset

class TNet(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        B = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2)[0]
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        iden = torch.eye(self.k, device=x.device).view(1, self.k * self.k).repeat(B, 1)
        return (x + iden).view(-1, self.k, self.k)

class PointNetSeg(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.input_transform = TNet(k=3)
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fcn1 = nn.Conv1d(1088, 512, 1)
        self.fcn2 = nn.Conv1d(512, 256, 1)
        self.fcn3 = nn.Conv1d(256, 128, 1)
        self.fcn4 = nn.Conv1d(128, num_classes, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        self.bn6 = nn.BatchNorm1d(128)

    def forward(self, x):
        B, N, _ = x.size()
        x = x.transpose(2, 1)
        trans = self.input_transform(x)
        x = torch.bmm(x.transpose(2, 1), trans).transpose(2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        point_features = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        global_feat = torch.max(x, 2, keepdim=True)[0].repeat(1, 1, N)
        x = torch.cat([point_features, global_feat], 1)
        x = F.relu(self.bn4(self.fcn1(x)))
        x = F.relu(self.bn5(self.fcn2(x)))
        x = F.relu(self.bn6(self.fcn3(x)))
        return self.fcn4(x).transpose(2, 1)

dataset = CubeDataset(root_dir='data/cubes_exports/')
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

model = PointNetSeg(num_classes=6)
model.train()

criterion = nn.CrossEntropyLoss()

for points, labels in dataloader:
    outputs = model(points)
    loss = criterion(outputs.reshape(-1, 6), labels.reshape(-1))
    print("Shape prédictions :", outputs.shape)
    print("Loss calculée :", loss.item())
    predicted_labels = outputs.argmax(dim=2)
    print("Exemple prédictions :", predicted_labels[0][:10])
    break
