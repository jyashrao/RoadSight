import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

# Import custom scripts
from dataset import get_data_loaders
from models_arch import PavementNetMT
from utils import (
    save_training_history,
    plot_training_curves,
    plot_confusion_matrix,
    generate_classification_report
)

# Configuration
DATASET_DIR = "dataset"
MODELS_DIR = "models"
BATCH_SIZE = 32
IMG_SIZE = 128
EPOCHS = 15
LEARNING_RATE = 0.001

def dice_loss(pred_logits, target, smooth=1.0):
    """Computes the Dice Loss for binary segmentation."""
    pred = torch.sigmoid(pred_logits)
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return 1. - dice

def compute_iou(pred_logits, target, threshold=0.5, epsilon=1e-6):
    """Computes Intersection over Union (IoU) for binary segmentation."""
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = (pred + target).clamp(0, 1).sum(dim=(1, 2, 3))
    iou = (intersection + epsilon) / (union + epsilon)
    return iou.mean().item()

def train_model(model, train_loader, val_loader, device, epochs):
    print("\n--- Training PavementNetMT (Multi-Task Model) ---")
    model = model.to(device)
    
    # Loss functions
    class_criterion = nn.CrossEntropyLoss()
    seg_criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
    
    history = {
        'train_loss': [], 'train_acc': [], 'train_iou': [],
        'val_loss': [], 'val_acc': [], 'val_iou': []
    }
    
    best_val_loss = float('inf')
    
    for epoch in range(1, epochs + 1):
        # 1. Training Phase
        model.train()
        running_loss = 0.0
        correct_cls = 0
        total_cls = 0
        total_iou = 0.0
        seg_samples_count = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for images, masks, labels in loop:
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            class_logits, seg_logits = model(images)
            
            # Compute classification loss
            loss_cls = class_criterion(class_logits, labels)
            
            # Compute segmentation loss only on non-blank masks
            non_blank_idx = (masks.sum(dim=(1, 2, 3)) > 0).nonzero(as_tuple=True)[0]
            if len(non_blank_idx) > 0:
                loss_seg_bce = seg_criterion(seg_logits[non_blank_idx], masks[non_blank_idx])
                loss_seg_dice = dice_loss(seg_logits[non_blank_idx], masks[non_blank_idx])
                loss_seg = loss_seg_bce + loss_seg_dice
                
                batch_iou = compute_iou(seg_logits[non_blank_idx], masks[non_blank_idx])
                total_iou += batch_iou * len(non_blank_idx)
                seg_samples_count += len(non_blank_idx)
            else:
                loss_seg = torch.tensor(0.0, device=device)
                batch_iou = 0.0
            
            # Joint Loss
            loss = loss_cls + loss_seg
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
            # Classification metrics
            _, predicted_cls = class_logits.max(1)
            total_cls += labels.size(0)
            correct_cls += predicted_cls.eq(labels).sum().item()
            
            # Update progress bar
            loop.set_postfix(
                loss=loss.item(), 
                cls_acc=100.0 * correct_cls / total_cls, 
                seg_iou=batch_iou
            )
            
        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = 100.0 * correct_cls / total_cls
        epoch_train_iou = total_iou / seg_samples_count if seg_samples_count > 0 else 0.0
        
        # 2. Validation Phase
        model.eval()
        val_running_loss = 0.0
        val_correct_cls = 0
        val_total_cls = 0
        val_total_iou = 0.0
        val_seg_samples = 0
        
        with torch.no_grad():
            for images, masks, labels in val_loader:
                images, masks, labels = images.to(device), masks.to(device), labels.to(device)
                
                class_logits, seg_logits = model(images)
                
                loss_cls = class_criterion(class_logits, labels)
                
                # Compute segmentation loss only on non-blank masks
                non_blank_idx = (masks.sum(dim=(1, 2, 3)) > 0).nonzero(as_tuple=True)[0]
                if len(non_blank_idx) > 0:
                    loss_seg_bce = seg_criterion(seg_logits[non_blank_idx], masks[non_blank_idx])
                    loss_seg_dice = dice_loss(seg_logits[non_blank_idx], masks[non_blank_idx])
                    loss_seg = loss_seg_bce + loss_seg_dice
                    
                    batch_iou = compute_iou(seg_logits[non_blank_idx], masks[non_blank_idx])
                    val_total_iou += batch_iou * len(non_blank_idx)
                    val_seg_samples += len(non_blank_idx)
                else:
                    loss_seg = torch.tensor(0.0, device=device)
                
                loss = loss_cls + loss_seg
                
                val_running_loss += loss.item() * images.size(0)
                
                _, predicted_cls = class_logits.max(1)
                val_total_cls += labels.size(0)
                val_correct_cls += predicted_cls.eq(labels).sum().item()
                
        epoch_val_loss = val_running_loss / len(val_loader.dataset)
        epoch_val_acc = 100.0 * val_correct_cls / val_total_cls
        epoch_val_iou = val_total_iou / val_seg_samples if val_seg_samples > 0 else 0.0
        
        scheduler.step(epoch_val_loss)
        
        # Save history
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['train_iou'].append(epoch_train_iou)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        history['val_iou'].append(epoch_val_iou)
        
        print(f"Epoch {epoch}: "
              f"Train Loss={epoch_train_loss:.4f}, Train Acc={epoch_train_acc:.2f}%, Train IoU={epoch_train_iou:.4f} | "
              f"Val Loss={epoch_val_loss:.4f}, Val Acc={epoch_val_acc:.2f}%, Val IoU={epoch_val_iou:.4f}")
        
        # Save best model weight
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            weights_path = os.path.join(MODELS_DIR, "pavementnet_mt.pth")
            torch.save(model.state_dict(), weights_path)
            print(f"--> Saved best model weights to {weights_path}")
            
    return history

def evaluate_model(model, test_loader, categories, device):
    print("\n--- Evaluating PavementNetMT on Test Set ---")
    weights_path = os.path.join(MODELS_DIR, "pavementnet_mt.pth")
    
    # Load best weights
    model.load_state_dict(torch.load(weights_path, weights_only=True))
    model = model.to(device)
    model.eval()
    
    y_true = []
    y_pred = []
    test_total_iou = 0.0
    test_seg_samples = 0
    
    with torch.no_grad():
        for images, masks, labels in test_loader:
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            class_logits, seg_logits = model(images)
            
            _, predicted = class_logits.max(1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            
            # Compute IoU only on non-blank masks
            non_blank_idx = (masks.sum(dim=(1, 2, 3)) > 0).nonzero(as_tuple=True)[0]
            if len(non_blank_idx) > 0:
                batch_iou = compute_iou(seg_logits[non_blank_idx], masks[non_blank_idx])
                test_total_iou += batch_iou * len(non_blank_idx)
                test_seg_samples += len(non_blank_idx)
            
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    accuracy = np.mean(y_true == y_pred) * 100.0
    test_iou = test_total_iou / test_seg_samples if test_seg_samples > 0 else 0.0
    
    print(f"Test Classification Accuracy: {accuracy:.2f}%")
    print(f"Test Segmentation Mean IoU: {test_iou:.4f}")
    
    # Save Confusion Matrix
    matrix_path = os.path.join(MODELS_DIR, "pavementnet_mt_conf_matrix.png")
    plot_confusion_matrix(y_true, y_pred, categories, matrix_path)
    print(f"--> Saved confusion matrix plot to {matrix_path}")
    
    report_dict, report_str = generate_classification_report(y_true, y_pred, categories)
    
    return {
        'test_accuracy': accuracy,
        'test_iou': test_iou,
        'report_dict': report_dict,
        'report_str': report_str
    }

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Data
    train_loader, val_loader, test_loader, categories = get_data_loaders(
        DATASET_DIR, batch_size=BATCH_SIZE, img_size=IMG_SIZE
    )
    
    # Save categories to categories.json
    with open(os.path.join(MODELS_DIR, 'categories.json'), 'w') as f:
        json.dump(categories, f)
        
    model = PavementNetMT(num_classes=len(categories))
    
    # 2. Train model
    history = train_model(model, train_loader, val_loader, device, EPOCHS)
    
    # Save training history log
    save_training_history(history, os.path.join(MODELS_DIR, "pavementnet_mt_history.json"))
    
    # 3. Evaluate model
    eval_metrics = evaluate_model(model, test_loader, categories, device)
    
    # Save training curves plot
    plot_training_curves(history, os.path.join(MODELS_DIR, "pavementnet_mt_training_curves.png"))
    print(f"--> Saved training curves plot to models/pavementnet_mt_training_curves.png")
    
    # 4. Save consolidated metrics summary file
    comparison_summary = {
        'PavementNetMT': {
            'test_accuracy': eval_metrics['test_accuracy'],
            'test_iou': eval_metrics['test_iou'],
            'report_str': eval_metrics['report_str'],
            'parameters_count': sum(p.numel() for p in model.parameters() if p.requires_grad)
        }
    }
    
    with open(os.path.join(MODELS_DIR, 'metrics_summary.json'), 'w') as f:
        json.dump(comparison_summary, f, indent=4)
    print("--> Saved metrics summary to models/metrics_summary.json")
    
    # 5. Export model to ONNX format
    onnx_path = os.path.join(MODELS_DIR, "pavementnet_mt.onnx")
    export_to_onnx(model, onnx_path, device)
    
    print("\n--- Multi-Task Model Training Complete! ---")

def export_to_onnx(model, save_path, device):
    """Exports the PyTorch model to ONNX format."""
    print("\n--- Exporting PavementNetMT to ONNX ---")
    model.eval()
    dummy_input = torch.randn(1, 3, 128, 128, device=device)
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['class_logits', 'seg_logits'],
        dynamic_axes={'input': {0: 'batch_size'},
                      'class_logits': {0: 'batch_size'},
                      'seg_logits': {0: 'batch_size'}}
    )
    print(f"--> Exported model to ONNX format at {save_path}")

if __name__ == "__main__":
    main()
