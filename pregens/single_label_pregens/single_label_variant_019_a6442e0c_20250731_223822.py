# Generated single_label variant 19
# Timestamp: 2025-07-31T22:38:22.615194
# Prompt hash: a6442e0c
# Original prompt: """Refactor the three `nn.Sequential` convolutional blocks into a single custom `nn.Module` for better code organization."""...

import torch
import torch.nn as nn
import torch.nn.functional as F

class SingleLabelClassCNN(nn.Module):
    """
    A Convolutional Neural Network for single-label image classification.
    Architecture: 3 conv layers, 2 FC layers.

    Args:
        num_classes (int): The number of possible classes for classification.
    """
    def __init__(self, num_classes):
        super(SingleLabelClassCNN, self).__init__()

        # --- Convolutional Block ---
        class ConvBlock(nn.Module):
            def __init__(self, in_channels, out_channels):
                super(ConvBlock, self).__init__()
                self.block = nn.Sequential(
                    nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, stride=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool2d(kernel_size=2, stride=2)
                )

            def forward(self, x):
                return self.block(x)

        self.conv1 = ConvBlock(3, 64)
        self.conv2 = ConvBlock(64, 128)
        self.conv3 = ConvBlock(128, 256)

        # --- Adaptive Pooling and Classifier Head ---
        # Adaptive pooling creates a fixed-size output
        # making the model flexible to different input image sizes.
        self.adaptive_pool = nn.AdaptiveAvgPool2d(output_size=(7, 7))

        # The classifier part consists of two fully connected layers.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512), # 256 channels * 7x7 pooled output
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes) # The final output layer
        )

    def forward(self, x):
        """
        Defines the forward pass of the model.
        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, 3, H, W).
        Returns:
            torch.Tensor: The output log probabilities of shape (batch_size, num_classes).
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.adaptive_pool(x)
        x = self.classifier(x)
        # Apply LogSoftmax for use with NLLLoss
        return F.log_softmax(x, dim=1)