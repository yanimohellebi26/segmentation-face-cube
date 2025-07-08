import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from CubeDataset0 import CubeDataset

class PointNet(nn.Module):
    def __init__(self, input_dim=3, num_classes=6):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU()
        )
        self.out = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.out(self.fc(x))

def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for pts, labels in loader:
            pts, labels = pts.to(device), labels.to(device)
            out = model(pts)
            pred = out.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.numel()
    return correct / total

def train(model, train_loader, val_loader, device, epochs=50, lr=0.001):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    accs = []
    for epoch in range(epochs):
        model.train()
        for pts, labels in train_loader:
            pts, labels = pts.to(device), labels.to(device)
            opt.zero_grad()
            loss = loss_fn(model(pts), labels)
            loss.backward(); opt.step()
        val_acc = evaluate(model, val_loader, device)
        accs.append(val_acc)
        print(f"Epoch {epoch+1}/{epochs} - Val Accuracy: {val_acc*100:.2f}%")
    return accs

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(CubeDataset("data/train", augment=True), batch_size=32, shuffle=True)
    val_loader = DataLoader(CubeDataset("data/val"), batch_size=32)
    test_loader = DataLoader(CubeDataset("data/test"), batch_size=32)
    model = PointNet(input_dim=3, num_classes=6)
    accs = train(model, train_loader, val_loader, device)
    final_acc = evaluate(model, test_loader, device)
    print(f"Final Test Accuracy: {final_acc*100:.2f}%")

if __name__ == "__main__":
    main()
