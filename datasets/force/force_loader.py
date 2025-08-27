import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def get_dataset_statistics():
    """
    Get pre-computed dataset statistics for normalization.
    These values were computed from the actual dataset and are fixed.
    """
    # Pre-computed statistics from the dataset
    mean = 0.3903
    std = 0.2576
    
    return [mean, mean, mean], [std, std, std]

def get_force_scaler():
    """
    Get pre-computed force scaler for the dataset.
    These values were computed from the actual dataset and are fixed.
    """
    # Pre-computed force statistics from the dataset
    force_mean = np.array([0.02149282, -0.04289948, 0.74291129])
    force_scale = np.array([0.19125882, 0.33103272, 0.20979201])
    
    # Create and set the scaler with pre-computed values
    scaler = StandardScaler()
    scaler.mean_ = force_mean
    scaler.scale_ = force_scale
    scaler.var_ = force_scale ** 2  # variance is scale squared
    
    return scaler

class ForceRegressionDataset(Dataset):
    """
    Custom dataset for force regression from images.
    Loads images from frames_bw directory and corresponding force labels from targets.csv
    """
    
    def __init__(self, csv_file, img_dir, transform=None, force_scaler=None):
      
        self.targets_df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.force_scaler = force_scaler
        
        # Extract only the columns we need: image_name, force_1, force_2, force_3
        self.data = self.targets_df[['image_name', 'force_1', 'force_2', 'force_3']].copy()
        
        # Convert force values to numpy array for easier processing
        self.force_values = self.data[['force_1', 'force_2', 'force_3']].values
        
        # Apply scaling if scaler is provided
        if self.force_scaler is not None:
            self.force_values = self.force_scaler.transform(self.force_values)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # Get image filename and force values
        img_name = self.data.iloc[idx]['image_name']
        force_values = self.force_values[idx]
        
        # Load image
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')  # Convert to RGB for consistency
        
        # Apply transforms if any
        if self.transform:
            image = self.transform(image)
        
        # Convert force values to tensor
        force_tensor = torch.FloatTensor(force_values)
        
        return image, force_tensor

def get_data(batch_size=32, train_split=0.8, random_seed=42, img_size=(256, 256)):
    """
    Create train and validation data loaders for force regression task.
    """
    
    # Set random seed for reproducibility
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    # Get pre-computed dataset statistics
    mean, std = get_dataset_statistics()
    print(f"Using pre-computed dataset normalization: mean={mean}, std={std}")
    
    # Define image transforms
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # Create dataset
    dataset = ForceRegressionDataset(
        csv_file=r'/home/ma1224/post_processing/data/force/targets.csv',
        img_dir=r'/home/ma1224/post_processing/data/force/frames_bw',
        transform=transform
    )
    
    # Calculate split sizes
    total_size = len(dataset)
    train_size = int(train_split * total_size)
    valid_size = total_size - train_size
    
    # Split dataset
    train_dataset, valid_dataset = random_split(
        dataset, 
        [train_size, valid_size],
        generator=torch.Generator().manual_seed(random_seed)
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, valid_loader

def get_data_with_scaling(batch_size=32, train_split=0.8, random_seed=42, img_size=(256, 256)):
    """
    Create train and validation data loaders with force value scaling.
    """
    
    # Set random seed for reproducibility
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    # Get pre-computed force scaler
    force_scaler = get_force_scaler()
    
    # Get pre-computed dataset statistics
    mean, std = get_dataset_statistics()
    print(f"Using pre-computed dataset normalization: mean={mean}, std={std}")
    
    # Define image transforms
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # Create dataset with scaling
    dataset = ForceRegressionDataset(
        csv_file=r'/home/ma1224/post_processing/data/force/targets.csv',
        img_dir=r'/home/ma1224/post_processing/data/force/frames_bw',
        transform=transform,
        force_scaler=force_scaler
    )
    
    # Calculate split sizes
    total_size = len(dataset)
    train_size = int(train_split * total_size)
    valid_size = total_size - train_size
    
    # Split dataset
    train_dataset, valid_dataset = random_split(
        dataset, 
        [train_size, valid_size],
        generator=torch.Generator().manual_seed(random_seed)
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, valid_loader, force_scaler

def visualize_batch(loader, num_samples=8):
    """
    Visualize a batch of images and their corresponding force values.
    """
    data_iter = iter(loader)
    images, forces = next(data_iter)
    
    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    images_denorm = images * std + mean
    
    # Create subplot
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        # Convert tensor to numpy and transpose for matplotlib
        img = images_denorm[i].numpy().transpose(1, 2, 0)
        img = np.clip(img, 0, 1)  # Clip to valid range
        
        axes[i].imshow(img)
        axes[i].set_title(f'Force: [{forces[i][0]:.3f}, {forces[i][1]:.3f}, {forces[i][2]:.3f}]')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def test_data_loader():
    """
    Test function to verify the data loader works correctly.
    """
    print("Testing data loader")
    
    # Test without scaling
    train_loader, valid_loader = get_data(batch_size=4, train_split=0.8)
    
    # Get a batch
    data_iter = iter(train_loader)
    images, forces = next(data_iter)
    
    print(f"Image batch shape: {images.shape}")
    print(f"Force batch shape: {forces.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Force dtype: {forces.dtype}")
    print(f"Force range: [{forces.min():.3f}, {forces.max():.3f}]")
    
    # Test with scaling
    train_loader_scaled, valid_loader_scaled, scaler = get_data_with_scaling(batch_size=4, train_split=0.8)
    
    # Get a batch from scaled loader
    data_iter_scaled = iter(train_loader_scaled)
    images_scaled, forces_scaled = next(data_iter_scaled)
    
    print(f"\nWith scaling:")
    print(f"Scaled force range: [{forces_scaled.min():.3f}, {forces_scaled.max():.3f}]")
    print(f"Scaler mean: {scaler.mean_}")
    print(f"Scaler scale: {scaler.scale_}")
    
if __name__ == "__main__":
    # Test the data loader
    test_data_loader() 