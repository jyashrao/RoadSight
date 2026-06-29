import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block.
    Recalibrates channel-wise feature responses to emphasize key textures.
    """
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        w = self.fc(x).view(b, c, 1, 1)
        return x * w


class SEResidualBlock(nn.Module):
    """
    A custom Residual Block equipped with a Squeeze-and-Excitation (SE) block.
    """
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(SEResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = F.relu(out)
        return out


class PavementNetMT(nn.Module):
    """
    Model: PavementNetMT (Squeeze-and-Excitation Residual Multi-Task CNN)
    A custom unified architecture that performs road pavement classification
    and road region segmentation simultaneously.
    """
    def __init__(self, num_classes=10):
        super(PavementNetMT, self).__init__()
        self.in_channels = 32
        
        # --- Shared Encoder Stem ---
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # 4 SE-Residual block layers (Encoder)
        self.layer1 = self._make_layer(32, stride=1)  # Output: 32 x 128 x 128
        self.layer2 = self._make_layer(64, stride=2)  # Output: 64 x 64 x 64
        self.layer3 = self._make_layer(128, stride=2) # Output: 128 x 32 x 32
        self.layer4 = self._make_layer(128, stride=2) # Output: 128 x 16 x 16 (Bottleneck)
        
        # --- Classification Head ---
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
        # --- Segmentation Decoder Head ---
        # Dec 1: 16x16 -> 32x32
        self.up1 = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # Dec 2: 32x32 -> 64x64
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Dec 3: 64x64 -> 128x128
        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Final pixel-level classifier (1 output channel for binary road vs background)
        self.final_seg = nn.Conv2d(32, 1, kernel_size=1)

    def _make_layer(self, out_channels, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            
        block = SEResidualBlock(self.in_channels, out_channels, stride, downsample)
        self.in_channels = out_channels
        return block

    def forward(self, x):
        # Shared Encoder Stem
        x = F.relu(self.bn1(self.conv1(x)))
        
        # Encoder stages
        x1 = self.layer1(x)  # 32 x 128 x 128
        x2 = self.layer2(x1) # 64 x 64 x 64
        x3 = self.layer3(x2) # 128 x 32 x 32
        x4 = self.layer4(x3) # 128 x 16 x 16 (Bottleneck)
        
        # --- Classification Head Branch ---
        pool = self.avgpool(x4)
        flat = torch.flatten(pool, 1)
        class_logits = self.classifier(flat)
        
        # --- Segmentation Decoder Head Branch ---
        # Dec 1
        up_1 = self.up1(x4)
        concat_1 = torch.cat([up_1, x3], dim=1) # Concatenate skip connection
        dec_1 = self.dec1(concat_1)
        
        # Dec 2
        up_2 = self.up2(dec_1)
        concat_2 = torch.cat([up_2, x2], dim=1) # Concatenate skip connection
        dec_2 = self.dec2(concat_2)
        
        # Dec 3
        up_3 = self.up3(dec_2)
        concat_3 = torch.cat([up_3, x1], dim=1) # Concatenate skip connection
        dec_3 = self.dec3(concat_3)
        
        # Final segmentation logit map
        seg_logits = self.final_seg(dec_3)
        
        return class_logits, seg_logits
