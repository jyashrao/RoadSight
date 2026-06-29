import os
import glob
from tqdm import tqdm
from PIL import Image
import numpy as np
import torch
from transformers import pipeline

def main():
    dataset_dir = "dataset"
    masks_dir = "dataset_masks"
    
    # 1. Initialize segmentation pipeline
    device = 0 if torch.cuda.is_available() else -1
    print(f"Initializing SegFormer segmentation pipeline on device: {'cuda' if device == 0 else 'cpu'}...")
    segmenter = pipeline(
        "image-segmentation", 
        model="nvidia/segformer-b0-finetuned-cityscapes-1024-1024", 
        device=device
    )
    
    # 2. Find all images
    categories = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    
    image_paths = []
    for category in categories:
        category_path = os.path.join(dataset_dir, category)
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            images = glob.glob(os.path.join(category_path, ext))
            image_paths.extend(images)
            
    print(f"Found {len(image_paths)} images to process.")
    
    # 3. Process each image and generate mask
    for img_path in tqdm(image_paths, desc="Generating road masks"):
        # Determine output mask path
        rel_path = os.path.relpath(img_path, dataset_dir)
        mask_path = os.path.join(masks_dir, os.path.splitext(rel_path)[0] + ".png")
        
        # Skip if mask already exists
        if os.path.exists(mask_path):
            continue
            
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        
        try:
            image = Image.open(img_path).convert('RGB')
            width, height = image.size
            
            # Run inference
            results = segmenter(image)
            
            # Find the 'road' mask
            road_mask_pil = None
            for result in results:
                if result['label'] == 'road':
                    road_mask_pil = result['mask']
                    break
            
            if road_mask_pil is not None:
                # Resize mask to match original image size if needed
                if road_mask_pil.size != (width, height):
                    road_mask_pil = road_mask_pil.resize((width, height), Image.Resampling.NEAREST)
                road_mask_pil.save(mask_path)
            else:
                # If no road detected, create a blank (black) mask
                blank_mask = Image.new('L', (width, height), 0)
                blank_mask.save(mask_path)
                
        except Exception as e:
            print(f"\nError processing {img_path}: {e}")

if __name__ == "__main__":
    main()
