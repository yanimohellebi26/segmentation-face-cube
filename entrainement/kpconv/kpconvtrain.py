import os, torch, torch.nn as nn
import numpy as np, matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
from kpconv.dataset import CubeDatasetKPConv, split_dataset
from kpconvmanuel import KPConvSegmentation

def custom_collate_fn(batch):
    max_points = max(item['points'].shape[0] for item in batch)
    def pad(x, dim): return torch.stack([
        torch.cat([item[x], torch.zeros(max_points - item[x].shape[0], item[x].shape[1 if dim==2 else 0])], dim=0)
        for item in batch
    ])
    return {'points': pad('points', 2), 'features': pad('features', 2), 'labels': pad('labels', 1)}

def train_kpconv():
    bs, epochs, patience, lr = 8, 300, 40, 1e-3
    train_files, val_files, _ = split_dataset("data/cubes_kpconv/")
    train_ds, val_ds = CubeDatasetKPConv(train_files), CubeDatasetKPConv(val_files)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=custom_collate_fn)
    
    model = KPConvSegmentation(num_classes=6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    loss_fn = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    
    best_acc, counter = 0, 0
    train_losses, val_losses, val_accs = [], [], []
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            optim.zero_grad()
            out = model(batch)
            loss = loss_fn(out.reshape(-1, 6), batch['labels'].reshape(-1).long())
            loss.backward(); optim.step()
            train_loss += loss.item()
        train_losses.append(train_loss / len(train_loader))
        
        # Validation
        model.eval(); val_loss = 0; correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(batch)
                val_loss += loss_fn(out.reshape(-1, 6), batch['labels'].reshape(-1).long()).item()
                preds = out.argmax(2)
                correct += (preds == batch['labels']).sum().item()
                total += batch['labels'].numel()
        acc = correct / total
        val_losses.append(val_loss / len(val_loader))
        val_accs.append(acc)
        
        print(f"Epoch {epoch+1:03d} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f} | Val Acc: {acc*100:.2f}%")
        
        if acc > best_acc:
            best_acc, counter = acc, 0
            torch.save({'model_state_dict': model.state_dict()}, "best_kpconv_model.pth")
            print(f"  -> Meilleur modèle sauvegardé ({best_acc*100:.2f}%)")
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping après {epoch+1} epochs.")
                break

    # Courbes
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.plot(train_losses); plt.plot(val_losses); plt.title("Loss")
    plt.subplot(1, 3, 2); plt.plot([a*100 for a in val_accs]); plt.title("Accuracy")
    plt.subplot(1, 3, 3); 
    plt.plot(train_losses, 'b-', label="Train Loss")
    plt.plot(val_losses, 'r-', label="Val Loss")
    plt.twinx().plot([a*100 for a in val_accs], 'g-', label="Val Acc")
    plt.title("Combined"); plt.tight_layout()
    plt.savefig("courbes_kpconv.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    train_kpconv()
