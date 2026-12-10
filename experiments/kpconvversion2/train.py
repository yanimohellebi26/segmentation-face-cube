import os, torch, time, warnings
import torch.nn as nn
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import matplotlib.pyplot as plt
from tqdm import tqdm

from kpconv import KPConvSegmentation, SegmentationLoss
from dataset import create_dataloaders

class Config:
    def __init__(self):
        self.data_dir = "data/cubes_kpconv"
        self.batch_size = 6
        self.num_workers = 0
        self.num_epochs = 150
        self.learning_rate = 0.003
        self.weight_decay = 1e-5
        self.patience = 25
        self.in_features = 1
        self.num_classes = 6
        self.dropout = 0.15
        self.save_dir = "checkpoints"
        self.scheduler_type = "cosine_restart"
        self.clip_grad = 0.5
        self.warmup_epochs = 5
        self.label_smoothing = 0.05
        self.log_interval = 5
        self.save_plots = True

def create_optimizer_scheduler(model, cfg):
    opt = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    sch = CosineAnnealingWarmRestarts(opt, T_0=20, eta_min=cfg.learning_rate * 0.01)
    return opt, sch

def train_one_epoch(model, loader, crit, opt, device, cfg, epoch):
    model.train(); loss_total = acc_total = n_pts = 0
    if epoch < cfg.warmup_epochs:
        for g in opt.param_groups:
            g['lr'] = cfg.learning_rate * (epoch + 1) / cfg.warmup_epochs
    for batch in tqdm(loader, desc=f"Epoch {epoch+1}", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        opt.zero_grad()
        out = model(batch)
        loss = crit(out, batch['labels'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
        opt.step()
        with torch.no_grad():
            pred = out.argmax(2)
            mask = (batch['labels'] != -1)
            correct = (pred[mask] == batch['labels'][mask]).sum().item()
            acc_total += correct
            n_pts += mask.sum().item()
        loss_total += loss.item()
    return loss_total / len(loader), acc_total / max(n_pts, 1)

def validate(model, loader, crit, device, cfg):
    model.eval(); losses = []; preds = []; targets = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Val", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch)
            loss = crit(out, batch['labels'])
            losses.append(loss.item())
            pred = out.argmax(2)
            mask = (batch['labels'] != -1)
            preds.extend(pred[mask].cpu().numpy())
            targets.extend(batch['labels'][mask].cpu().numpy())
    if not preds: return 0, 0, [0]*cfg.num_classes
    preds, targets = np.array(preds), np.array(targets)
    global_acc = np.mean(preds == targets)
    class_acc = [np.mean(preds[targets == i] == i) if (targets == i).any() else 0 for i in range(cfg.num_classes)]
    return np.mean(losses), global_acc, class_acc

def train():
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _, weights = create_dataloaders(cfg.data_dir, cfg.batch_size, cfg.num_workers, seed=42)
    model = KPConvSegmentation(cfg.in_features, cfg.num_classes, cfg.dropout).to(device)
    criterion = SegmentationLoss(-1, weights.to(device), cfg.label_smoothing)
    opt, sch = create_optimizer_scheduler(model, cfg)

    best_acc, patience = 0, 0
    metrics = {'train_losses': [], 'val_losses': [], 'train_accs': [], 'val_accs': [], 'class_accs': [], 'lr': []}

    for epoch in range(cfg.num_epochs):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, opt, device, cfg, epoch)
        v_loss, v_acc, v_class = validate(model, val_loader, criterion, device, cfg)
        sch.step()

        metrics['train_losses'].append(t_loss)
        metrics['val_losses'].append(v_loss)
        metrics['train_accs'].append(t_acc)
        metrics['val_accs'].append(v_acc)
        metrics['class_accs'].append(v_class)
        metrics['lr'].append(opt.param_groups[0]['lr'])

        if v_acc > best_acc:
            best_acc, patience = v_acc, 0
            os.makedirs(cfg.save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(cfg.save_dir, 'best_model.pth'))
        else:
            patience += 1
            if patience >= cfg.patience:
                break
        if (epoch + 1) % cfg.log_interval == 0:
            print(f"E{epoch+1}: T-Loss={t_loss:.4f} Acc={t_acc:.2%} | V-Loss={v_loss:.4f} Acc={v_acc:.2%}")
    if cfg.save_plots:
        plot(metrics, cfg)
    return metrics

def plot(m, cfg):
    e = range(1, len(m['train_losses']) + 1)
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    plt.plot(e, m['train_losses'], label='Train'); plt.plot(e, m['val_losses'], label='Val')
    plt.legend(); plt.title("Loss")
    plt.subplot(1,2,2)
    plt.plot(e, np.array(m['train_accs']) * 100, label='Train')
    plt.plot(e, np.array(m['val_accs']) * 100, label='Val')
    plt.legend(); plt.title("Accuracy (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.save_dir, "training_curves.png"), dpi=300)
    plt.show()

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    train()
