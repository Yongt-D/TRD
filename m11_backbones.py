"""M11: alternative visual backbones behind an unchanged CMCE + decoder.

The premise under test is "backbone-agnostic". To test it honestly, ONLY the
feature extractor may change: CMCE's config (`scale_channels`, `feature_keys`),
the decoder, the segmentation head, the text pathway, the optimiser and the
data must all stay as they were in M8/M10.

So every backbone here re-exposes exactly the UNet contract:

    forward_with_features(x) -> (predictions, features)

    encoder_0   64ch  stride 1    (512x512)
    encoder_1  128ch  stride 2    (256x256)
    encoder_2  256ch  stride 4    (128x128)   <- CMCE
    encoder_3  512ch  stride 8    ( 64x64 )   <- CMCE
    encoder_4  512ch  stride 16   ( 32x32 )   <- CMCE
    bottleneck 512ch  stride 16   ( 32x32 )   <- CMCE

Declared consequences of that choice, so they are not discovered later:

* A 1x1 projection (conv-BN-ReLU) is inserted after each borrowed feature map
  to hit the channel spec. It is trained from scratch and is part of the
  backbone, not of CMCE.
* MobileNetV2 has no stride-1 feature, so `encoder_0` comes from a small
  from-scratch stem convolution on the input image. The UNet baseline gets its
  `encoder_0` from its own stem, so this is the matched choice.
* The decoder is UNet's own `Up` blocks, re-instantiated at the same channel
  widths. It is trained from scratch for every backbone, including UNet.
* Pretrained weights are fine-tuned, not frozen -- the UNet baseline trains all
  of its parameters, so freezing would confound backbone identity with
  trainable capacity.
"""
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones.unet import DoubleConv, Up

logger = logging.getLogger(__name__)

# the contract, (channels, stride)
SPEC = {
    "encoder_0": (64, 1),
    "encoder_1": (128, 2),
    "encoder_2": (256, 4),
    "encoder_3": (512, 8),
    "encoder_4": (512, 16),
}


def _proj(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _AdaptedBackbone(nn.Module):
    """Shared decoder + feature-contract plumbing."""

    def __init__(self, out_channels=1, bilinear=True, dropout=0.1):
        super().__init__()
        self.return_features = True
        f = 2 if bilinear else 1
        self.up1 = Up(1024, 512 // f, bilinear, dropout)
        self.up2 = Up(512, 256 // f, bilinear, dropout)
        self.up3 = Up(256, 128 // f, bilinear, dropout)
        self.up4 = Up(128, 64, bilinear, dropout)
        self.outc = nn.Conv2d(64, out_channels, 1)
        self.aligned_features = None
        self.aligned_features_layer = "bottleneck"
        self.feature_fusion = None

    def extract(self, x):
        raise NotImplementedError

    def forward(self, x):
        return self.forward_with_features(x)[0]

    def forward_with_features(self, x):
        e = self.extract(x)
        for k, (c, s) in SPEC.items():
            got = tuple(e[k].shape[1:])
            want = (c, x.shape[-2] // s, x.shape[-1] // s)
            if got != want:
                raise RuntimeError(f"{type(self).__name__}: {k} is {got}, contract wants {want}")
        d0 = self.up1(e["encoder_4"], e["encoder_3"])
        d1 = self.up2(d0, e["encoder_2"])
        d2 = self.up3(d1, e["encoder_1"])
        d3 = self.up4(d2, e["encoder_0"])
        pred = self.outc(d3)
        feats = dict(e)
        feats["bottleneck"] = e["encoder_4"]
        feats.update(decoder_0=d0, decoder_1=d1, decoder_2=d2, decoder_3=d3,
                     predictions=pred)
        return pred, feats


class MobileNetV2Backbone(_AdaptedBackbone):
    """ImageNet-pretrained MobileNetV2 (torchvision), inverted residuals.

    Taps: idx1 (16ch s2), idx3 (24ch s4), idx6 (32ch s8), idx13 (96ch s16),
    idx18 (1280ch s32). The stride-32 tap is upsampled to stride 16 so the whole
    network is used rather than truncating it at idx13.
    """

    TAPS = {1: 16, 3: 24, 6: 32, 13: 96, 18: 1280}

    def __init__(self, in_channels=3, out_channels=1, pretrained=True, **kw):
        super().__init__(out_channels=out_channels, **kw)
        import torchvision
        w = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = torchvision.models.mobilenet_v2(weights=w).features
        if in_channels != 3:
            raise ValueError("MobileNetV2 adapter assumes 3-channel input")
        self.stem = DoubleConv(in_channels, SPEC["encoder_0"][0])
        self.p1 = _proj(self.TAPS[1], SPEC["encoder_1"][0])
        self.p2 = _proj(self.TAPS[3], SPEC["encoder_2"][0])
        self.p3 = _proj(self.TAPS[6], SPEC["encoder_3"][0])
        self.p4 = _proj(self.TAPS[18], SPEC["encoder_4"][0])
        logger.info("MobileNetV2 backbone (pretrained=%s)", pretrained)

    def extract(self, x):
        taps = {}
        h = x
        for i, layer in enumerate(self.features):
            h = layer(h)
            if i in self.TAPS:
                taps[i] = h
        b = F.interpolate(taps[18], scale_factor=2, mode="bilinear", align_corners=False)
        return dict(encoder_0=self.stem(x), encoder_1=self.p1(taps[1]),
                    encoder_2=self.p2(taps[3]), encoder_3=self.p3(taps[6]),
                    encoder_4=self.p4(b))


class DinoV3ViTBackbone(_AdaptedBackbone):
    """DINOv3 ViT-B/16 (timm, self-supervised). A transformer, so a different
    inductive bias from both UNet and MobileNetV2.

    Patch tokens from four evenly spaced blocks are reshaped to 32x32 maps and
    resampled to the contract's strides -- the standard ViT-adapter recipe. The
    stride-1 and stride-2 maps cannot come from a /16 ViT at all, so they come
    from from-scratch stem convolutions; this is declared, not hidden.
    """

    def __init__(self, in_channels=3, out_channels=1, pretrained=True,
                 model_name="vit_base_patch16_dinov3.lvd1689m", **kw):
        super().__init__(out_channels=out_channels, **kw)
        import timm
        self.vit = timm.create_model(model_name, pretrained=pretrained,
                                     num_classes=0, dynamic_img_size=True)
        d = self.vit.embed_dim
        nb = len(self.vit.blocks)
        self.take = [nb // 4 - 1, nb // 2 - 1, 3 * nb // 4 - 1, nb - 1]
        self.stem0 = DoubleConv(in_channels, SPEC["encoder_0"][0])
        self.stem1 = nn.Sequential(nn.MaxPool2d(2),
                                   DoubleConv(SPEC["encoder_0"][0], SPEC["encoder_1"][0]))
        self.p2 = _proj(d, SPEC["encoder_2"][0])
        self.p3 = _proj(d, SPEC["encoder_3"][0])
        self.p4 = _proj(d, SPEC["encoder_4"][0])
        logger.info("DINOv3 ViT backbone %s (pretrained=%s), taps %s",
                    model_name, pretrained, self.take)

    def extract(self, x):
        H, W = x.shape[-2:]
        # timm implements DINOv3 ViTs as `Eva`, which has no
        # get_intermediate_layers; forward_intermediates is the generic API and
        # returns NCHW maps with the prefix tokens already stripped.
        feats = self.vit.forward_intermediates(
            x, indices=self.take, norm=True, output_fmt="NCHW",
            intermediates_only=True)
        f2, f3, f4 = feats[1], feats[2], feats[3]
        e0 = self.stem0(x)
        e1 = self.stem1(e0)
        up = lambda t, s: F.interpolate(t, size=(H // s, W // s), mode="bilinear",
                                        align_corners=False)
        return dict(encoder_0=e0, encoder_1=e1,
                    encoder_2=self.p2(up(f2, 4)), encoder_3=self.p3(up(f3, 8)),
                    encoder_4=self.p4(up(f4, 16)))


REGISTRY = {"mobilenetv2": MobileNetV2Backbone, "dinov3_vitb": DinoV3ViTBackbone}


def build_backbone(name, in_channels=3, out_channels=1, pretrained=True):
    if name not in REGISTRY:
        raise KeyError(f"unknown backbone {name!r}; have {sorted(REGISTRY)}")
    return REGISTRY[name](in_channels=in_channels, out_channels=out_channels,
                          pretrained=pretrained)
