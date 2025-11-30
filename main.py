import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import ChestXRayDataset
from models import ResNet18Classifier
from trainer import train_model
from args import get_args

def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])

    for fold in range(5):
        train_df = pd.read_csv(os.path.join(args.csv_dir, f'fold_{fold}_train.csv'))
        val_df = pd.read_csv(os.path.join(args.csv_dir, f'fold_{fold}_val.csv'))

        train_dataset = ChestXRayDataset(train_df, transform=transform)
        val_dataset = ChestXRayDataset(val_df, transform=transform)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

        model = ResNet18Classifier(num_classes=3, pretrained=True)
        train_model(model, train_loader, val_loader, fold, device,
                    epochs=args.epochs, lr=args.lr)

if __name__ == "__main__":
    main()
