# Generated image_regression variant 20
# Timestamp: 2025-07-31T23:49:59.938192
# Prompt hash: e8c295a1
# Original prompt: """Make the model slightly deeper by adding a small convolutional block with 1x1 convolutions after `conv3`."""...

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
        # This part of the architecture is kept identical to your original model
        # to extract features from the input image.
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Small convolutional block after conv3
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=1, padding=0, stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=1, padding=0, stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        # --- Adaptive Pooling and Classifier Head ---
        self.adaptive_pool = nn.AdaptiveAvgPool2d(output_size=(7, 7))

        # The classifier (or regressor in this case) part.
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            # In the original classification model, this was `num_classes`.
            nn.Linear(512, output_size)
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
        x = self.conv4(x)
        x = self.adaptive_pool(x)
        x = self.regressor(x)
        # For regression, we want the direct linear output of the model.
        return x