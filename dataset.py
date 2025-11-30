import torch
from torch.utils.data import Dataset
from PIL import Image

class ChestXRayDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['Path']).convert('RGB')
        label = row['Label_num']

        if self.transform:
            img = self.transform(img)

        return {'img': img, 'label': label}
