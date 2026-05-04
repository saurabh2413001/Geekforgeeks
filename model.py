# model.py — DeepLabV3+ with ResNet50 backbone via torchvision

import torch
import torchvision
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.models.segmentation.deeplabv3 import DeepLabHead

from config import NUM_CLASSES


def get_model(pretrained=True):
    """
    Load DeepLabV3+ with a ResNet-50 backbone pre-trained on COCO.
    Replace the classifier head for our NUM_CLASSES.
    """
    weights = (
        torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
        if pretrained else None
    )
    model = deeplabv3_resnet50(weights=weights)

    # Replace final classifier for our number of classes
    model.classifier = DeepLabHead(2048, NUM_CLASSES)

    # Also replace aux classifier
    if model.aux_classifier is not None:
        from torchvision.models.segmentation.fcn import FCNHead
        model.aux_classifier = FCNHead(1024, NUM_CLASSES)

    return model