import torch, os, numpy as np
from torch.utils.data import Dataset

class CubeDataset(Dataset):
    def __init__(self, root, augment=False):
        self.files = sorted([os.path.join(root, f) for f in os.listdir(root) if f.endswith(".txt")])
        self.augment = augment

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        data = np.loadtxt(self.files[idx])
        pts, labels = data[:, :3], data[:, 3].astype(int)
        pts -= np.mean(pts, axis=0)
        pts /= np.max(np.linalg.norm(pts, axis=1))
        if self.augment:
            angle = np.random.uniform(0, 2*np.pi)
            rot = np.array([[np.cos(angle), -np.sin(angle), 0],
                            [np.sin(angle),  np.cos(angle), 0],
                            [0, 0, 1]])
            pts = pts @ rot.T
        return torch.tensor(pts, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)
