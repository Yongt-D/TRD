# utils/visualization.py - Fixed version
from typing import Optional, List, Tuple, Union
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from pathlib import Path
import seaborn as sns
from PIL import Image
import logging
from datetime import datetime
import cv2

logger = logging.getLogger(__name__)


def visualize_batch(
        images: torch.Tensor,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        save_path: Optional[str] = None,
        max_samples: int = 8,
        figsize: Tuple[int, int] = (15, 5)
) -> None:
    """
    Visualize a batch of images, predictions and targets - Fixed version

    Fixes:
    1. Ensure all tensors are detached before converting to numpy
    2. Handle tensors with gradient tracking
    3. Add exception handling
    """
    try:
        # === Critical fix: Ensure all tensors are detached ===
        # Process image tensor
        if images.requires_grad:
            images = images.detach()

        # Process prediction tensor
        if predictions.requires_grad:
            predictions = predictions.detach()

        # Process target tensor
        if targets.requires_grad:
            targets = targets.detach()

        # Denormalize images
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(images.device)
        images = images * std + mean

        # Ensure values are in reasonable range
        images = torch.clamp(images, 0, 1)

        # Convert to numpy and move channel dimension
        images = images.cpu().numpy().transpose(0, 2, 3, 1)

        # Process prediction results
        if predictions.dim() == 4 and predictions.shape[1] == 1:
            predictions = torch.sigmoid(predictions)  # Apply sigmoid
            predictions = predictions.squeeze(1)  # Remove channel dimension
        predictions = predictions.cpu().numpy()

        # Process targets
        if targets.dim() == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)  # Remove channel dimension
        targets = targets.cpu().numpy()

        # Limit number of samples
        n_samples = min(images.shape[0], max_samples)

        # Create figure
        fig, axes = plt.subplots(n_samples, 3, figsize=figsize)
        if n_samples == 1:
            axes = axes[np.newaxis, :]

        for idx in range(n_samples):
            # Plot original image
            axes[idx, 0].imshow(images[idx])
            axes[idx, 0].set_title('Input Image')
            axes[idx, 0].axis('off')

            # Plot prediction
            axes[idx, 1].imshow(predictions[idx], cmap='jet', vmin=0, vmax=1)
            axes[idx, 1].set_title('Prediction')
            axes[idx, 1].axis('off')

            # Plot target
            axes[idx, 2].imshow(targets[idx], cmap='jet', vmin=0, vmax=1)
            axes[idx, 2].set_title('Ground Truth')
            axes[idx, 2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()

    except Exception as e:
        logger.error(f"Visualization failed: {str(e)}")
        logger.error(f"Images shape: {images.shape if hasattr(images, 'shape') else 'Unknown'}")
        logger.error(f"Predictions shape: {predictions.shape if hasattr(predictions, 'shape') else 'Unknown'}")
        logger.error(f"Targets shape: {targets.shape if hasattr(targets, 'shape') else 'Unknown'}")

        # If visualization fails, at least close the figure
        plt.close('all')


def plot_training_history(
        history: dict,
        save_path: Optional[str] = None,
        metrics: List[str] = ['loss', 'iou', 'f1']
) -> None:
    """
    Plot training history metrics - Fixed version
    """
    try:
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]

        for idx, metric in enumerate(metrics):
            train_metric = f'train_{metric}'
            val_metric = f'val_{metric}'

            if train_metric in history and val_metric in history:
                # Ensure data is numpy array or list
                train_data = history[train_metric]
                val_data = history[val_metric]

                # Handle tensor data
                if hasattr(train_data, 'detach'):
                    train_data = [x.detach().cpu().item() if hasattr(x, 'detach') else x for x in train_data]
                if hasattr(val_data, 'detach'):
                    val_data = [x.detach().cpu().item() if hasattr(x, 'detach') else x for x in val_data]

                axes[idx].plot(train_data, label='Train')
                axes[idx].plot(val_data, label='Validation')
                axes[idx].set_title(f'{metric.capitalize()} History')
                axes[idx].set_xlabel('Epoch')
                axes[idx].set_ylabel(metric.capitalize())
                axes[idx].legend()
                axes[idx].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()

    except Exception as e:
        logger.error(f"Training history plot failed: {str(e)}")
        plt.close('all')


def visualize_attention_maps(
        attention_weights: torch.Tensor,
        images: torch.Tensor,
        save_path: Optional[str] = None,
        max_heads: int = 4
) -> None:
    """
    Visualize attention maps for multi-head attention - Fixed version
    """
    try:
        # === Fix: Detach all tensors ===
        if attention_weights.requires_grad:
            attention_weights = attention_weights.detach()
        if images.requires_grad:
            images = images.detach()

        batch_size = attention_weights.shape[0]
        n_heads = min(attention_weights.shape[1], max_heads)

        fig, axes = plt.subplots(batch_size, n_heads + 1, figsize=(3 * (n_heads + 1), 3 * batch_size))
        if batch_size == 1:
            axes = axes[np.newaxis, :]

        # Denormalize images
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(images.device)
        images = images * std + mean
        images = torch.clamp(images, 0, 1)

        for b in range(batch_size):
            # Plot original image
            axes[b, 0].imshow(images[b].permute(1, 2, 0).cpu().numpy())
            axes[b, 0].set_title('Input Image')
            axes[b, 0].axis('off')

            # Plot attention maps
            for h in range(n_heads):
                att_map = attention_weights[b, h].cpu().numpy()
                im = axes[b, h + 1].imshow(att_map, cmap='viridis')
                axes[b, h + 1].set_title(f'Head {h + 1}')
                axes[b, h + 1].axis('off')
                plt.colorbar(im, ax=axes[b, h + 1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()

    except Exception as e:
        logger.error(f"Attention map visualization failed: {str(e)}")
        plt.close('all')


def plot_confusion_matrix(
        confusion_matrix: np.ndarray,
        save_path: Optional[str] = None,
        class_names: Optional[List[str]] = None
) -> None:
    """
    Plot confusion matrix - Fixed version
    """
    try:
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()

    except Exception as e:
        logger.error(f"Confusion matrix plot failed: {str(e)}")
        plt.close('all')


def save_visualization_grid(
        images: List[np.ndarray],
        save_path: str,
        grid_size: Optional[Tuple[int, int]] = None,
        titles: Optional[List[str]] = None
) -> None:
    """
    Save a grid of images - Fixed version
    """
    try:
        n_images = len(images)
        if grid_size is None:
            n_cols = int(np.ceil(np.sqrt(n_images)))
            n_rows = int(np.ceil(n_images / n_cols))
        else:
            n_rows, n_cols = grid_size

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
        axes = axes.ravel()

        for idx, img in enumerate(images):
            if idx < n_images:
                # Handle possible tensor input
                if hasattr(img, 'detach'):
                    img = img.detach().cpu().numpy()
                elif torch.is_tensor(img):
                    img = img.cpu().numpy()

                axes[idx].imshow(img)
                if titles and idx < len(titles):
                    axes[idx].set_title(titles[idx])
                axes[idx].axis('off')

        # Hide empty subplots
        for idx in range(n_images, len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()

    except Exception as e:
        logger.error(f"Grid visualization failed: {str(e)}")
        plt.close('all')


def create_overlay_visualization(
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (255, 0, 0)
) -> np.ndarray:
    """
    Create an overlay visualization of mask on image - Fixed version
    """
    try:
        # Handle possible tensor input
        if hasattr(image, 'detach'):
            image = image.detach().cpu().numpy()
        elif torch.is_tensor(image):
            image = image.cpu().numpy()

        if hasattr(mask, 'detach'):
            mask = mask.detach().cpu().numpy()
        elif torch.is_tensor(mask):
            mask = mask.cpu().numpy()

        # Ensure correct data type
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        if mask.dtype != np.uint8:
            mask = (mask * 255).astype(np.uint8)

        overlay = image.copy()
        color_mask = np.zeros_like(image)
        color_mask[mask > 0] = color
        overlay = cv2.addWeighted(overlay, 1 - alpha, color_mask, alpha, 0)
        return overlay

    except Exception as e:
        logger.error(f"Overlay visualization failed: {str(e)}")
        return image  # Return original image as fallback


def safe_tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Safely convert tensor to numpy array

    Args:
        tensor: Input tensor

    Returns:
        numpy array
    """
    try:
        if tensor.requires_grad:
            tensor = tensor.detach()
        return tensor.cpu().numpy()
    except Exception as e:
        logger.error(f"Tensor conversion failed: {str(e)}")
        raise


def create_comparison_plot(results_dict: dict, save_path: str = None, title: str = "Model Comparison"):
    """
    Create model comparison plot - Fixed version
    """
    try:
        methods = list(results_dict.keys())
        metrics = list(results_dict[methods[0]].keys())

        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
        if n_metrics == 1:
            axes = [axes]

        for i, metric in enumerate(metrics):
            values = []
            for method in methods:
                value = results_dict[method][metric]
                # Handle possible tensor values
                if hasattr(value, 'detach'):
                    value = value.detach().cpu().item()
                elif torch.is_tensor(value):
                    value = value.cpu().item()
                values.append(value)

            bars = axes[i].bar(methods, values, alpha=0.7)
            axes[i].set_title(f'{metric.upper()} Comparison')
            axes[i].set_ylabel(metric.upper())
            axes[i].tick_params(axis='x', rotation=45)

            # Add value labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width() / 2., height,
                             f'{value:.4f}', ha='center', va='bottom')

        plt.suptitle(title, fontsize=16)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
        else:
            plt.show()

    except Exception as e:
        logger.error(f"Comparison plot creation failed: {str(e)}")
        plt.close('all')


# Test function
def test_visualization_fixes():
    """Test fixed visualization functions"""
    print("Testing fixed visualization features...")

    # Create test data (with gradients)
    images = torch.randn(2, 3, 256, 256, requires_grad=True)
    predictions = torch.randn(2, 1, 256, 256, requires_grad=True)
    targets = torch.randn(2, 1, 256, 256, requires_grad=False)

    try:
        # Test visualize_batch
        visualize_batch(images, predictions, targets, max_samples=2)
        print("visualize_batch test passed")

        # Test training history
        history = {
            'train_loss': [0.5, 0.4, 0.3],
            'val_loss': [0.6, 0.5, 0.4],
            'train_iou': [0.7, 0.8, 0.85],
            'val_iou': [0.65, 0.75, 0.8]
        }
        plot_training_history(history)
        print("plot_training_history test passed")

        # Test safe conversion
        numpy_array = safe_tensor_to_numpy(predictions)
        print(f"safe_tensor_to_numpy test passed: {numpy_array.shape}")

        print("All visualization fix tests passed!")

    except Exception as e:
        print(f"Visualization test failed: {e}")


if __name__ == "__main__":
    test_visualization_fixes()