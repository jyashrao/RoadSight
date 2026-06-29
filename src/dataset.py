import os
import glob
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import random

class RoadPavementDataset(Dataset):
    """Custom Dataset for Road Pavement images and corresponding masks."""
    def __init__(self, file_paths, labels, is_train=False):
        self.file_paths = file_paths
        self.labels = labels
        self.is_train = is_train

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        # Determine mask path: replace 'dataset' folder with 'dataset_masks' and change ext to .png
        norm_path = os.path.normpath(img_path)
        parts = norm_path.split(os.sep)
        
        # Find 'dataset' and replace it with 'dataset_masks'
        if 'dataset' in parts:
            idx_dataset = parts.index('dataset')
            parts[idx_dataset] = 'dataset_masks'
        
        # Force mask extension to be .png
        mask_filename = os.path.splitext(parts[-1])[0] + '.png'
        parts[-1] = mask_filename
        mask_path = os.sep.join(parts)
        
        # Load mask (L mode for grayscale/binary)
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
        else:
            # Fallback to blank mask of same size if not found
            mask = Image.new('L', image.size, 0)
            
        # Apply matching transformations
        if self.is_train:
            # Resize
            image = TF.resize(image, (128, 128))
            mask = TF.resize(mask, (128, 128), interpolation=TF.InterpolationMode.NEAREST)
            
            # Synchronized random horizontal flip
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
                
            # Synchronized random vertical flip
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
                
            # Synchronized random rotation
            if random.random() > 0.5:
                angle = random.uniform(-15, 15)
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
                
            # Light color jitter for image only
            jitter = transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)
            image = jitter(image)
        else:
            # Resize val/test sets
            image = TF.resize(image, (128, 128))
            mask = TF.resize(mask, (128, 128), interpolation=TF.InterpolationMode.NEAREST)
            
        # Image Normalization
        img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image_tensor = img_transform(image)
        
        # Mask conversion: convert PIL Image to PyTorch tensor, scale to [0, 1] and threshold
        mask_tensor = transforms.ToTensor()(mask)
        mask_tensor = (mask_tensor > 0.5).float()
        
        return image_tensor, mask_tensor, label

def get_data_loaders(dataset_dir, batch_size=32, img_size=128):
    """
    Scans the dataset directory, performs a stratified train/val/test split (80/10/10),
    creates PyTorch Datasets with synchronized image-mask transforms, and returns Dataloaders.
    """
    categories = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    class_to_idx = {cat: i for i, cat in enumerate(categories)}
    
    all_file_paths = []
    all_labels = []
    
    for category in categories:
        category_path = os.path.join(dataset_dir, category)
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            images = glob.glob(os.path.join(category_path, ext))
            for img_path in images:
                all_file_paths.append(img_path)
                all_labels.append(class_to_idx[category])
                
    print(f"Found {len(all_file_paths)} images across {len(categories)} categories.")
    
    # Stratified train/val/test split (80% train, 10% val, 10% test)
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        all_file_paths, all_labels, test_size=0.20, stratify=all_labels, random_state=42
    )
    
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.50, stratify=temp_labels, random_state=42
    )
    
    print(f"Data split: Train={len(train_paths)}, Val={len(val_paths)}, Test={len(test_paths)}")
    
    # Create datasets
    train_dataset = RoadPavementDataset(train_paths, train_labels, is_train=True)
    val_dataset = RoadPavementDataset(val_paths, val_labels, is_train=False)
    test_dataset = RoadPavementDataset(test_paths, test_labels, is_train=False)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader, categories
