# Generated image_regression variant 2
# Timestamp: 2025-07-31T23:44:19.157112
# Prompt hash: ce67a65b
# Original prompt: """Re-balance the architecture for a better trade-off between parameter count and prediction accuracy."""...

import torch
import torch.nn as nn
import torch.nn.functional as F

class ImageRegressionCNN(nn.Module):
    """
    A Convolutional Neural Network for an image regression task.
    This model takes an image as input and outputs 3 continuous values.
    Architecture: 3 conv layers, 2 FC layers.

    Args:
        output_size (int): The number of output values for the regression task.
                           Default is 3.
    """
    def __init__(self, output_size=3):
        super(ImageRegressionCNN, self).__init__()

        # --- Convolutional Blocks ---
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # --- Adaptive Pooling and Classifier Head ---
        self.adaptive_pool = nn.AdaptiveAvgPool2d(output_size=(4, 4))

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, output_size)
        )

    def forward(self, x):
        """
        Defines the forward pass of the model.
        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, 3, H, W).
        Returns:
            torch.Tensor: The regression output of shape (batch_size, output_size).
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.adaptive_pool(x)
        x = self.regressor(x)
        return x