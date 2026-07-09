"""Baseline models for deepfake detection comparison with ISTVT."""

from models.baselines.cnn_lstm import CNNLSTMBaseline
from models.baselines.resnet18_baseline import ResNet18Baseline
from models.baselines.xception_baseline import XceptionBaseline

__all__ = ["XceptionBaseline", "ResNet18Baseline", "CNNLSTMBaseline"]
