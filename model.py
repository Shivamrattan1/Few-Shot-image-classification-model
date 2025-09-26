import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

# Prototypical Network
class PrototypicalNetwork(nn.Module):
    def __init__(self, backbone):
        super(PrototypicalNetwork, self).__init__()
        self.backbone = backbone

    def forward(self, support, query):
        support_features = self.backbone(support)
        query_features = self.backbone(query)
        support_features = support_features.view(-1, 5, support_features.shape[-1])  # N_WAY = 5
        prototypes = support_features.mean(dim=1)
        distances = torch.cdist(query_features, prototypes)
        logits = -distances
        return logits

# Load backbone (ResNet-18)
def load_backbone():
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    return backbone