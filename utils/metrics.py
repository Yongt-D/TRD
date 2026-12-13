# utils/metrics.py - Complete fixed version

import torch
import torch.nn.functional as F
from typing import Dict


def calculate_metrics(pred_probs: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """
    Calculate evaluation metrics for binary segmentation.

    Important: This function expects probability tensors (already passed through Sigmoid) as input.

    Args:
        pred_probs (torch.Tensor): Model output [probability] results, values in [0, 1].
        targets (torch.Tensor): Ground truth labels, values in [0, 1].
        threshold (float): Binarization threshold.

    Returns:
        Dict[str, float]: Dictionary containing various metrics.
    """
    # Ensure inputs are on CPU
    pred_probs = pred_probs.detach().cpu()
    targets = targets.detach().cpu()

    # ==============================================================================
    # Critical fix: Removed torch.sigmoid(predictions) here
    # because the input is already probability values passed through sigmoid.
    # ==============================================================================
    predictions_binary = (pred_probs > threshold).float()
    targets_binary = (targets > 0.5).float()  # Ensure labels are also properly binarized

    # Add a small epsilon to prevent division by zero
    epsilon = 1e-8

    # Calculate confusion matrix elements
    true_positives = torch.sum(predictions_binary * targets_binary)
    false_positives = torch.sum(predictions_binary * (1 - targets_binary))
    false_negatives = torch.sum((1 - predictions_binary) * targets_binary)

    # Calculate IoU
    intersection = true_positives
    union = true_positives + false_positives + false_negatives
    iou = (intersection / (union + epsilon)).item()

    # Calculate precision
    precision = (true_positives / (true_positives + false_positives + epsilon)).item()

    # Calculate recall
    recall = (true_positives / (true_positives + false_negatives + epsilon)).item()

    # Calculate F1 score
    f1 = 2 * (precision * recall) / (precision + recall + epsilon)

    return {
        'iou': iou,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def dice_loss(predictions: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """
    Calculate Dice loss

    Args:
        predictions (torch.Tensor): Model output [Logits] predictions.
        targets (torch.Tensor): Ground truth labels.
        smooth (float): Smoothing factor to avoid division by zero.

    Returns:
        torch.Tensor: Dice loss value.
    """
    # Dice loss needs sigmoid internally
    predictions = torch.sigmoid(predictions)

    # Flatten predictions and targets
    predictions = predictions.view(-1)
    targets = targets.view(-1)

    intersection = (predictions * targets).sum()
    dice = (2. * intersection + smooth) / (predictions.sum() + targets.sum() + smooth)

    return 1 - dice


class DiceLoss(torch.nn.Module):
    """Dice loss function class"""

    def __init__(self, smooth: float = 1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return dice_loss(predictions, targets, self.smooth)


class CombinedLoss(torch.nn.Module):
    """Combined loss function: weighted sum of BCE loss and Dice loss"""

    def __init__(self, weights: Dict[str, float] = {'bce': 0.5, 'dice': 0.5}):
        super(CombinedLoss, self).__init__()
        self.weights = weights
        self.bce = torch.nn.BCEWithLogitsLoss()  # This loss function has built-in Sigmoid, so input should be Logits
        self.dice = DiceLoss()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Ensure CombinedLoss receives Logits
        bce_loss = self.bce(predictions, targets)
        dice_loss_val = self.dice(predictions, targets)
        return self.weights['bce'] * bce_loss + self.weights['dice'] * dice_loss_val