import os, torch, warnings
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

class CubeDataset(Dataset):
    def __init__(self, file_list, transform=None, augment_data=False):
        self.files = [f for f in file_list if os.path.exists(f)]
        self.transform = transform
        self.augment_data = augment_data

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        try:
            data = np.loadtxt(self.files[idx])
            if data.ndim != 2 or data.shape[1] != 4: raise ValueError
            pts, lbls = data[:, :3].astype(np.float32), data[:, 3].astype(np.int64)
            lbls = np.clip(lbls, 0, 5)
            pts = self._normalize(pts)
            if self.augment_data: pts = self._augment(pts)
            if self.transform: pts = self.transform(pts)
            feats = np.ones((pts.shape[0], 1), dtype=np.float32)
            return {
                'points': torch.tensor(pts),
                'features': torch.tensor(feats),
                'labels': torch.tensor(lbls)
            }
        except: return self._default_sample()

    def _normalize(self, pts):
        pts -= np.mean(pts, axis=0)
        norm = np.linalg.norm(pts, axis=1).max()
        return pts / norm if norm > 0 else pts

    def _augment(self, pts):
        a = np.random.uniform(0, 2*np.pi)
        R = np.array([[np.cos(a), -np.sin(a), 0],
                      [np.sin(a),  np.cos(a), 0],
                      [0, 0, 1]])
        pts = pts @ R.T + np.random.normal(0, 0.01, pts.shape)
        return pts * np.random.uniform(0.9, 1.1)

    def _default_sample(self):
        pts = np.array([[-.5,-.5,-.5],[.5,-.5,-.5],[-.5,.5,-.5],[.5,.5,-.5],
                        [-.5,-.5,.5],[.5,-.5,.5],[-.5,.5,.5],[.5,.5,.5]], dtype=np.float32)
        feats = np.ones((8, 1), dtype=np.float32)
        lbls = np.array([0,1,2,3,4,5,0,1], dtype=np.int64)
        return {
            'points': torch.tensor(pts),
            'features': torch.tensor(feats),
            'labels': torch.tensor(lbls)
        }

def collate_fn(batch):
    valid = [b for b in batch if isinstance(b, dict) and all(k in b for k in ['points','features','labels'])]
    max_pts = max(b['points'].shape[0] for b in valid)
    B = len(valid); D = valid[0]['points'].shape[1]; F = valid[0]['features'].shape[1]
    pts = torch.zeros(B, max_pts, D); feats = torch.zeros(B, max_pts, F)
    lbls = torch.full((B, max_pts), -1, dtype=torch.long)
    for i, b in enumerate(valid):
        n = b['points'].shape[0]
        pts[i, :n], feats[i, :n], lbls[i, :n] = b['points'], b['features'], b['labels']
    return {'points': pts, 'features': feats, 'labels': lbls}

def split_dataset(root, val_ratio=0.2, test_ratio=0.1, seed=42):
    files = sorted([os.path.join(root, f) for f in os.listdir(root) if f.endswith('.txt')])
    train, temp = train_test_split(files, test_size=val_ratio+test_ratio, random_state=seed)
    val, test = train_test_split(temp, test_size=test_ratio/(val_ratio+test_ratio), random_state=seed)
    return train, val, test

def get_class_weights(file_list, num_classes=6):
    counts = np.zeros(num_classes)
    for f in file_list[:100]:
        try:
            labels = np.loadtxt(f)[:, 3].astype(int)
            for l in labels: 
                if 0 <= l < num_classes: counts[l] += 1
        except: continue
    total = counts.sum()
    if total == 0: return torch.ones(num_classes)
    freq = counts / total
    weights = 1. / (freq + 1e-8)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)

def create_dataloaders(root, batch_size=8, num_workers=0, val_ratio=0.2, test_ratio=0.1, 
                       augment_train=True, seed=42):
    train_files, val_files, test_files = split_dataset(root, val_ratio, test_ratio, seed)
    train_ds = CubeDataset(train_files, augment_data=augment_train)
    val_ds = CubeDataset(val_files); test_ds = CubeDataset(test_files)
    weights = get_class_weights(train_files)
    train_dl = DataLoader(train_ds, batch_size, True, collate_fn, num_workers,
                          pin_memory=torch.cuda.is_available(), drop_last=True)
    val_dl = DataLoader(val_ds, batch_size, False, collate_fn, num_workers,
                        pin_memory=torch.cuda.is_available())
    test_dl = DataLoader(test_ds, batch_size, False, collate_fn, num_workers,
                         pin_memory=torch.cuda.is_available())
    return train_dl, val_dl, test_dl, weights
