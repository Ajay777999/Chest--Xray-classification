import torch
import os

def save_checkpoint(fold, epoch, model, train_loss, val_loss, val_metric,
                    best_val_metric=None, prev_model_path=None):
    if best_val_metric is None or val_metric > best_val_metric:
        model_path = f"checkpoint_fold{fold}.pt"
        if prev_model_path and os.path.exists(prev_model_path):
            os.remove(prev_model_path)
        torch.save(model.state_dict(), model_path)
        return val_metric, model_path
    return best_val_metric, prev_model_path
