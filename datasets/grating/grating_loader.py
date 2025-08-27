import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, List
import glob

class GratingDataset(Dataset):
    
    def __init__(self, data_dir: str, transform=None):
        """
        Initialize the dataset.
        """
        self.data_dir = data_dir
        self.transform = transform if transform is not None else transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
        ])
        
        # Get all grating directories (1-7)
        self.grating_dirs = sorted([d for d in os.listdir(data_dir) 
                                if os.path.isdir(os.path.join(data_dir, d)) and d.isdigit()])
        
        # Create image paths and labels
        self.image_paths = []
        self.labels = []
        
        for grating_id in self.grating_dirs:
            grating_dir = os.path.join(data_dir, grating_id, 'frames_bw')
            if os.path.exists(grating_dir):
                # Get all PNG files in the frames_bw directory
                image_files = glob.glob(os.path.join(grating_dir, '*.png'))
                image_files.sort()  # Ensure consistent ordering
                
                for image_file in image_files:
                    self.image_paths.append(image_file)
                    # Convert grating_id to 0-indexed labels (1->0, 2->1, ..., 7->6)
                    self.labels.append(int(grating_id) - 1)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
       
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')  # Convert to RGB
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a zero tensor as fallback
            return torch.zeros((3, 64, 64)), label

def get_data(batch_size: int, 
             data_dir: str = r"/home/ma1224/post_processing/data/grating/trans_circle",
             train_split: float = 0.8,
             num_workers: int = 4,
             shuffle: bool = True) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation data loaders for grating classification.
    """
    
    # Create the full dataset
    full_dataset = GratingDataset(data_dir)
    
    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    valid_size = total_size - train_size
    
    # Ensure we have enough data for both splits
    if train_size < 1 or valid_size < 1:
        raise ValueError(f"Insufficient data for split: total={total_size}, train={train_size}, valid={valid_size}")
    
    # Split the dataset with fixed seed for reproducibility
    train_dataset, valid_dataset = random_split(
        full_dataset, 
        [train_size, valid_size],
        generator=torch.Generator().manual_seed(42)  # For reproducible splits
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,  # No need to shuffle validation data
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, valid_loader

def get_class_names(data_dir: str = r"/home/ma1224/post_processing/data/grating/trans_circle") -> List[str]:
    """
    Get the class names (grating IDs) for the dataset.
    """
    grating_dirs = sorted([d for d in os.listdir(data_dir) 
                        if os.path.isdir(os.path.join(data_dir, d)) and d.isdigit()])
    return grating_dirs

def get_dataset_info(data_dir: str = r"/home/ma1224/post_processing/data/grating/trans_circle") -> dict:
    """
    Get information about the dataset structure.
    """
    grating_dirs = sorted([d for d in os.listdir(data_dir) 
                        if os.path.isdir(os.path.join(data_dir, d)) and d.isdigit()])
    
    info = {
        'num_classes': len(grating_dirs),
        'class_names': grating_dirs,
        'total_images': 0,
        'images_per_class': {}
    }
    
    for grating_id in grating_dirs:
        grating_dir = os.path.join(data_dir, grating_id, 'frames_bw')
        if os.path.exists(grating_dir):
            image_files = glob.glob(os.path.join(grating_dir, '*.png'))
            num_images = len(image_files)
            info['images_per_class'][grating_id] = num_images
            info['total_images'] += num_images
    
    return info

# Example usage and testing
if __name__ == "__main__":
    # Test the data loading
    print("Testing data loading")
    
    # Get dataset info
    info = get_dataset_info()
    print(f"Dataset info: {info}")
     
    # Create data loaders
    train_loader, valid_loader = get_data(batch_size=32)

    # Test a batch
    for batch_idx, (images, labels) in enumerate(train_loader):
        print(f"Batch {batch_idx}:")
        print(f"  Images shape: {images.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Label range: {labels.min().item()} to {labels.max().item()}")
        print(f"  Sample labels: {labels[:5].tolist()}")
        break