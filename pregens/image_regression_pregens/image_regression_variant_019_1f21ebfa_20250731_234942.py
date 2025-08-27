# Generated image_regression variant 19
# Timestamp: 2025-07-31T23:49:42.263023
# Prompt hash: 1f21ebfa
# Original prompt: """Refactor the regressor head into its own `nn.Module` class for better encapsulation."""...

import torch
import torch.nn as nn
import torch.nn.functional as F

class RegressionHead(nn.Module):
    """
    A regression head for the ImageRegressionCNN model.
    This module takes a flattened tensor as input and outputs 3 continuous values.
    """
    def __init__(self, input_size, output_size=3):
        super(RegressionHead, self).__init__()
        self.linear1 = nn.Linear(input_size, 512)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(512, output_size)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x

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

        # --- Adaptive Pooling and Classifier Head ---
        self.adaptive_pool = nn.AdaptiveAvgPool2d(output_size=(7, 7))

        # The classifier (or regressor in this case) part.
        self.regressor = RegressionHead(input_size=256 * 7 * 7, output_size=output_size)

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
        x = torch.flatten(x, 1)
        x = self.regressor(x)
        # For regression, we want the direct linear output of the model.
        return x