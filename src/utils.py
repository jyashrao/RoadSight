import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import torch

def save_training_history(history, file_path):
    """Saves the training logs (accuracy, loss) to a JSON file."""
    with open(file_path, 'w') as f:
        json.dump(history, f, indent=4)

def plot_training_curves(history, save_path):
    """
    Generates training curves for Loss, Classification Accuracy, and Segmentation IoU
    for the multi-task model, saving the 3-panel figure to save_path.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 1. Plot Loss Curves
    axes[0].plot(epochs, history['train_loss'], label='Train Loss', color='#58a6ff', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], '--', label='Val Loss', color='#ff7b72', linewidth=2)
    axes[0].set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, linestyle=':', alpha=0.6)
    
    # 2. Plot Classification Accuracy Curves
    axes[1].plot(epochs, history['train_acc'], label='Train Acc', color='#56d364', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], '--', label='Val Acc', color='#bc8cff', linewidth=2)
    axes[1].set_title('Classification Accuracy (%)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, linestyle=':', alpha=0.6)
    
    # 3. Plot Segmentation IoU Curves
    axes[2].plot(epochs, history['train_iou'], label='Train IoU', color='#d5b35c', linewidth=2)
    axes[2].plot(epochs, history['val_iou'], '--', label='Val IoU', color='#39d353', linewidth=2)
    axes[2].set_title('Segmentation Mean IoU', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Epochs')
    axes[2].set_ylabel('mIoU')
    axes[2].legend()
    axes[2].grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, categories, save_path):
    """
    Generates a heatmap of the confusion matrix and saves it.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=categories, yticklabels=categories)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def generate_classification_report(y_true, y_pred, categories):
    """Returns classification report as a dictionary and string."""
    report_dict = classification_report(y_true, y_pred, target_names=categories, output_dict=True)
    report_str = classification_report(y_true, y_pred, target_names=categories)
    return report_dict, report_str

def get_activation_maps(model, img_tensor, layer_idx=0):
    """
    Extracts the activation maps from the first few conv layers of a model.
    """
    import torch.nn.functional as F
    model.eval()
    with torch.no_grad():
        if hasattr(model, 'conv1') and hasattr(model, 'bn1'):
            # For PavementNetMT (Stem: Conv1 -> BN1 -> ReLU)
            x = F.relu(model.bn1(model.conv1(img_tensor)))
            return x.squeeze(0).cpu().numpy()
        elif hasattr(model, 'conv1'):
            # For SimpleCNN and ResidualCNN
            x = model.conv1(img_tensor)
            return x.squeeze(0).cpu().numpy()
        elif hasattr(model, 'bn1'):
            # For DeepCNN
            x = model.bn1(model.conv1(img_tensor))
            return x.squeeze(0).cpu().numpy()
    return None
