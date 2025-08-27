import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import json


class PoseDataset(Dataset):    
    def __init__(self, image_paths, targets, transform=None):
     
        self.image_paths = image_paths
        self.targets = targets
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')  # Convert to RGB for consistency
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)
        
        # Get targets (pose_1 and pose_6)
        target = torch.FloatTensor(self.targets[idx])
        
        return image, target


def get_data(batch_size=32, test_size=0.2, random_state=42, image_size=(64, 64), 
             normalize=True, augment_train=False):
    """
    Create train and validation data loaders for pose estimation (image regression).
    Input: tactile images, Output: [pose_1, pose_6] regression values
    """
    
    # Fixed absolute paths to data files
    image_dir = r"D:\Masters_Dissertation\ViTacTip_dataset_Imperial\Pose\Pose\trans_circle\trans_circle\edge_2d\frames_bw"
    targets_file = r"D:\Masters_Dissertation\ViTacTip_dataset_Imperial\Pose\Pose\trans_circle\trans_circle\edge_2d\targets.csv"
    
    # Verify paths exist
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not os.path.exists(targets_file):
        raise FileNotFoundError(f"Targets file not found: {targets_file}")
    
    # Load targets CSV
    df = pd.read_csv(targets_file)
    
    # Extract image names and pose targets (pose_1 and pose_6)
    image_names = df['image_name'].values
    pose_targets = df[['pose_1', 'pose_6']].values
    
    # Create absolute paths for all images
    image_paths = [os.path.join(image_dir, img_name) for img_name in image_names]
    
    # Verify all images exist
    missing_images = [path for path in image_paths if not os.path.exists(path)]
    if missing_images:
        print(f"Warning: {len(missing_images)} images not found. Continuing with available images.")
        # Filter out missing images
        valid_indices = [i for i, path in enumerate(image_paths) if os.path.exists(path)]
        image_paths = [image_paths[i] for i in valid_indices]
        pose_targets = pose_targets[valid_indices]
    
    # Split data into train and validation sets
    train_paths, valid_paths, train_targets, valid_targets = train_test_split(
        image_paths, pose_targets, test_size=test_size, random_state=random_state
    )
    
    # Define transforms
    base_transforms = [
        transforms.Resize(image_size),
        transforms.ToTensor()
    ]
    
    # Add normalization if requested (using dataset-specific statistics)
    if normalize:
        base_transforms.append(
            transforms.Normalize(mean=[0.426602, 0.409783, 0.398002], std=[0.264544, 0.266200, 0.265225])
        )
    
    # Training transforms (with optional augmentation)
    train_transform_list = []
    if augment_train:
        train_transform_list.extend([
            transforms.Resize(image_size),
            transforms.ToTensor()
        ])
    else:
        train_transform_list = base_transforms.copy()
    
    if normalize and augment_train:
        train_transform_list.append(
            transforms.Normalize(mean=[0.426602, 0.409783, 0.398002], std=[0.264544, 0.266200, 0.265225])
        )
    
    train_transform = transforms.Compose(train_transform_list)
    valid_transform = transforms.Compose(base_transforms)
    
    # Create datasets
    train_dataset = PoseDataset(train_paths, train_targets, transform=train_transform)
    valid_dataset = PoseDataset(valid_paths, valid_targets, transform=valid_transform)
    
    # Create data loaders (num_workers=0 for Windows compatibility)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    valid_loader = DataLoader(
        valid_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, valid_loader


def get_dataset_info():
    """
    Get information about the dataset
    """
    # Fixed absolute paths
    meta_file = r"D:\Masters_Dissertation\ViTacTip_dataset_Imperial\Pose\Pose\trans_circle\trans_circle\edge_2d\meta.json"
    targets_file = r"D:\Masters_Dissertation\ViTacTip_dataset_Imperial\Pose\Pose\trans_circle\trans_circle\edge_2d\targets.csv"
    
    info = {}
    
    # Load metadata if available
    if os.path.exists(meta_file):
        with open(meta_file, 'r') as f:
            meta_data = json.load(f)
        info['metadata'] = meta_data
    
    # Load targets info
    if os.path.exists(targets_file):
        df = pd.read_csv(targets_file)
        info['num_samples'] = len(df)
        info['columns'] = list(df.columns)
        info['pose_1_stats'] = {
            'min': df['pose_1'].min(),
            'max': df['pose_1'].max(),
            'mean': df['pose_1'].mean(),
            'std': df['pose_1'].std()
        }
        info['pose_6_stats'] = {
            'min': df['pose_6'].min(),
            'max': df['pose_6'].max(),
            'mean': df['pose_6'].mean(),
            'std': df['pose_6'].std()
        }
    
    return info


if __name__ == "__main__":
    # Example usage and testing
    print("Testing pose data loader")
    
    # Get dataset info
    info = get_dataset_info()
    print("\nDataset Info:")
    for key, value in info.items():
        print(f"{key}: {value}")
    
    # Create data loaders
    try:
        train_loader, valid_loader = get_data(batch_size=16, test_size=0.2)
        
        print(f"\nData loaders created successfully!")
        print(f"Train batches: {len(train_loader)}")
        print(f"Valid batches: {len(valid_loader)}")
        
        # Test loading a batch
        print("\nTesting batch loading")
        for images, targets in train_loader:
            print(f"Batch shape - Images: {images.shape}, Targets: {targets.shape}")
            print(f"Image dtype: {images.dtype}, Target dtype: {targets.dtype}")
            print(f"Sample targets: {targets[:3]}")
            break
            
    except Exception as e:
        print(f"Error creating data loaders: {e}")
