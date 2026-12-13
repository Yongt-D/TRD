"""
Centralized Configuration Constants for CRBS Project
Multi-Scale Cross-Modal Transformer Alignment for Remote Sensing Building Segmentation
"""

from dataclasses import dataclass
from typing import List, Tuple
import torch


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # UNet backbone
    unet_in_channels: int = 3
    unet_base_channels: int = 64
    unet_depth: int = 5
    unet_channel_multipliers: Tuple[int, ...] = (1, 2, 4, 8, 8)  # [64, 128, 256, 512, 512]

    # Text encoder
    text_dim: int = 2048  # CLIP/BLIP embedding dimension

    # MSCTA (Multi-Scale Cross-Modal Transformer Alignment)
    mscta_scales: List[int] = None  # Will be [2, 3, 4, 5] for UNet levels
    mscta_hidden_dim: int = 256
    mscta_num_heads: int = 8
    mscta_num_layers: int = 2
    mscta_dropout: float = 0.1
    mscta_use_contrastive: bool = True

    # Feature dimensions at different scales
    scale_channels: Tuple[int, ...] = (128, 256, 512, 512)  # Channels at L2, L3, L4, L5

    # Output
    num_classes: int = 1  # Binary segmentation (building vs background)

    def __post_init__(self):
        if self.mscta_scales is None:
            self.mscta_scales = [2, 3, 4, 5]  # UNet decoder levels


@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    # Optimization
    learning_rate: float = 1e-4
    alignment_lr: float = 5e-5
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"

    # Training schedule
    num_epochs: int = 100
    batch_size: int = 2
    accumulation_steps: int = 1
    warmup_epochs: int = 10

    # Mixed precision
    use_amp: bool = True

    # Gradient clipping
    max_grad_norm: float = 1.0

    # Early stopping
    patience: int = 20
    min_delta: float = 1e-4

    # Checkpointing
    save_every: int = 5
    keep_last_n: int = 3


@dataclass
class LossConfig:
    """Loss function weights and parameters"""
    # Main segmentation losses
    bce_weight: float = 0.5
    dice_weight: float = 0.3
    focal_weight: float = 0.2
    tversky_weight: float = 0.0  # Optional

    # Boundary and semantic losses
    boundary_weight: float = 0.1
    use_boundary_loss: bool = True

    # Contrastive alignment loss (MSCTA innovation)
    contrastive_weight: float = 0.15
    contrastive_temperature: float = 0.07

    # Focal loss parameters
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    # Tversky loss parameters
    tversky_alpha: float = 0.5
    tversky_beta: float = 0.5

    # Progressive mixing (text feature influence)
    initial_mixing_weight: float = 0.10
    final_mixing_weight: float = 0.30
    mixing_warmup_epochs: int = 10


@dataclass
class DataConfig:
    """Data loading and augmentation configuration"""
    # Data paths (to be set at runtime)
    data_root: str = ""
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"

    # Image preprocessing
    image_size: Tuple[int, int] = (512, 512)
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Data loading
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

    # Augmentation
    use_augmentation: bool = True
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    rotation_degrees: int = 90
    color_jitter: bool = True

    # Text processing
    use_multiple_texts: bool = True
    max_texts_per_sample: int = 3
    text_dropout_prob: float = 0.1  # Randomly drop text features for robustness


@dataclass
class AlignmentConfig:
    """Cross-modal alignment specific configuration"""
    # Attention gates (legacy - kept for compatibility)
    spatial_attention_weight: float = 0.6  # alpha
    channel_attention_weight: float = 0.4  # beta

    # MSCTA specific
    use_mscta: bool = True
    mscta_bidirectional: bool = True  # Both V→T and T→V attention
    mscta_residual: bool = True

    # Scale fusion
    adaptive_scale_fusion: bool = True
    learnable_scale_weights: bool = True

    # Progressive refinement
    use_progressive_refinement: bool = True
    refinement_stages: int = 2


@dataclass
class SystemConfig:
    """System and hardware configuration"""
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_ids: List[int] = None

    # Reproducibility
    seed: int = 42
    deterministic: bool = True
    benchmark: bool = True

    # Logging
    log_interval: int = 10
    eval_interval: int = 1
    visualize_interval: int = 5

    # Paths
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    output_dir: str = "outputs"

    def __post_init__(self):
        if self.gpu_ids is None:
            self.gpu_ids = [0]


# ============================================================================
# Global Configuration Instances
# ============================================================================

# Default configurations
MODEL_CFG = ModelConfig()
TRAIN_CFG = TrainingConfig()
LOSS_CFG = LossConfig()
DATA_CFG = DataConfig()
ALIGN_CFG = AlignmentConfig()
SYSTEM_CFG = SystemConfig()


# ============================================================================
# Utility Functions
# ============================================================================

def get_progressive_mixing_weight(epoch: int,
                                   warmup_epochs: int = None,
                                   initial_weight: float = None,
                                   final_weight: float = None) -> float:
    """
    Calculate progressive mixing weight for text feature influence.

    Args:
        epoch: Current training epoch
        warmup_epochs: Number of warmup epochs
        initial_weight: Starting weight
        final_weight: Final weight after warmup

    Returns:
        Current mixing weight
    """
    if warmup_epochs is None:
        warmup_epochs = LOSS_CFG.mixing_warmup_epochs
    if initial_weight is None:
        initial_weight = LOSS_CFG.initial_mixing_weight
    if final_weight is None:
        final_weight = LOSS_CFG.final_mixing_weight

    if epoch >= warmup_epochs:
        return final_weight
    else:
        # Linear warmup
        progress = epoch / warmup_epochs
        return initial_weight + (final_weight - initial_weight) * progress


def get_scale_spatial_size(base_size: Tuple[int, int], scale_level: int) -> Tuple[int, int]:
    """
    Calculate spatial size at a given UNet scale level.

    Args:
        base_size: Original image size (H, W)
        scale_level: UNet level (0=original, 1=H/2, 2=H/4, etc.)

    Returns:
        Spatial size at the given scale
    """
    h, w = base_size
    divisor = 2 ** scale_level
    return (h // divisor, w // divisor)


def print_config_summary():
    """Print summary of all configurations"""
    configs = {
        "Model": MODEL_CFG,
        "Training": TRAIN_CFG,
        "Loss": LOSS_CFG,
        "Data": DATA_CFG,
        "Alignment": ALIGN_CFG,
        "System": SYSTEM_CFG
    }

    print("=" * 80)
    print("CRBS Configuration Summary")
    print("=" * 80)

    for name, cfg in configs.items():
        print(f"\n{name} Configuration:")
        print("-" * 80)
        for field, value in cfg.__dict__.items():
            if not field.startswith('_'):
                print(f"  {field:.<40} {value}")

    print("=" * 80)


if __name__ == "__main__":
    print_config_summary()
