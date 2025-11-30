import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm
from utils import save_checkpoint
import numpy as np

def train_model(model, train_loader, val_loader, cur_fold, device, epochs=5, lr=1e-4):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_metric = None
    best_model_path = None

    for epoch in range(epochs):
        model.train()
        training_loss = 0

        for batch in tqdm(train_loader, desc=f"Fold {cur_fold} Epoch {epoch+1}"):
            inputs = batch['img'].to(device)
            targets = batch['label'].to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            training_loss += loss.item()

        training_loss /= len(train_loader)
        val_loss, val_acc = validate_model(model, val_loader, criterion, device)

        print(f"Fold {cur_fold} Epoch {epoch+1} | "
              f"Train Loss: {training_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc:.4f}")

        best_val_metric, best_model_path = save_checkpoint(
            cur_fold, epoch, model, [], [], val_acc,
            best_val_metric=best_val_metric,
            prev_model_path=best_model_path
        )

def validate_model(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            inputs = batch['img'].to(device)
            targets = batch['label'].to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            val_loss += loss.item()

            preds = F.softmax(outputs, dim=1).argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    val_loss /= len(val_loader)
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    val_acc = balanced_accuracy_score(all_targets, all_preds)
    return val_loss, val_acc
