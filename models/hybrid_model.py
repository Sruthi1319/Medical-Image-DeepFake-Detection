
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


# -----------------------------------------
# 1. Haar Discrete Wavelet Transform (DWT)
# -----------------------------------------
class DWTLayer(nn.Module):
    def __init__(self):
        super().__init__()

        haar_filters = torch.tensor([
            [[0.5, 0.5], [0.5, 0.5]],       # LL
            [[0.5, -0.5], [0.5, -0.5]],     # LH
            [[0.5, 0.5], [-0.5, -0.5]],     # HL
            [[0.5, -0.5], [-0.5, 0.5]]      # HH
        ], dtype=torch.float32)

        # Four filters for each RGB channel
        filters = haar_filters.unsqueeze(1).repeat(3, 1, 1, 1)

        self.register_buffer("filters", filters)

    def forward(self, x):
        return F.conv2d(
            x,
            self.filters,
            stride=2,
            padding=0,
            groups=3
        )


# -----------------------------------------
# 2. DWT Feature Extraction Branch
# -----------------------------------------
class DWTFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        self.dwt = DWTLayer()

        self.features = nn.Sequential(
            nn.Conv2d(12, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.dwt(x)
        return self.features(x)


# -----------------------------------------
# 3. Channel Attention
# -----------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(channels // reduction, 8)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.shared_mlp(self.avg_pool(x))
        maximum = self.shared_mlp(self.max_pool(x))

        attention = self.sigmoid(avg + maximum)

        return x * attention


# -----------------------------------------
# 4. Spatial Attention
# -----------------------------------------
class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            2, 1,
            kernel_size=7,
            padding=3,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        maximum = torch.max(x, dim=1, keepdim=True)[0]

        combined = torch.cat([avg, maximum], dim=1)

        attention = self.sigmoid(self.conv(combined))

        return x * attention


# -----------------------------------------
# 5. Hybrid ResNet50 + DWT + Attention
# -----------------------------------------
class HybridMedicalModel(nn.Module):

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()

        # Spatial feature extraction
        weights = (
            ResNet50_Weights.DEFAULT if pretrained else None
        )

        self.resnet = resnet50(weights=weights)

        self.resnet.fc = nn.Identity()

        # Frequency feature extraction
        self.dwt_branch = DWTFeatureExtractor()

        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(
                2048 + 256,
                512,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        # Attention mechanism
        self.channel_attention = ChannelAttention(512)
        self.spatial_attention = SpatialAttention()

        # Classification
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        # ResNet50 spatial features
        spatial_features = self.resnet.conv1(x)
        spatial_features = self.resnet.bn1(spatial_features)
        spatial_features = self.resnet.relu(spatial_features)
        spatial_features = self.resnet.maxpool(spatial_features)

        spatial_features = self.resnet.layer1(spatial_features)
        spatial_features = self.resnet.layer2(spatial_features)
        spatial_features = self.resnet.layer3(spatial_features)
        spatial_features = self.resnet.layer4(spatial_features)

        # DWT frequency features
        frequency_features = self.dwt_branch(x)

        # Match spatial dimensions
        frequency_features = F.adaptive_avg_pool2d(
            frequency_features,
            output_size=spatial_features.shape[-2:]
        )

        # Combine both feature branches
        combined = torch.cat(
            [spatial_features, frequency_features],
            dim=1
        )

        fused = self.fusion(combined)

        # Attention
        attended = self.channel_attention(fused)
        attended = self.spatial_attention(attended)

        # Classification logits
        pooled = self.pool(attended)

        output = self.classifier(pooled)

        return output
