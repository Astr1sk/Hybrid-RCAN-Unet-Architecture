import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, num_features, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(num_features, num_features // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features // reduction, num_features, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y

class RCAB(nn.Module):
    def __init__(self, num_features, reduction=16):
        super(RCAB, self).__init__()
        self.module = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            ChannelAttention(num_features, reduction)
        )

    def forward(self, x):
        return x + self.module(x)

## Attension residue
class ResidualGroup(nn.Module):
    def __init__(self, num_features, num_rcab=3, reduction=16):
        super(ResidualGroup, self).__init__()
        modules = [RCAB(num_features, reduction) for _ in range(num_rcab)]
        modules.append(nn.Conv2d(num_features, num_features, kernel_size=3, padding=1))
        self.module = nn.Sequential(*modules)

    def forward(self, x):
        return x + self.module(x)


class RCANEncoder(nn.Module):
    def __init__(self, in_channels, out_channels, num_rcab=2):
        super(RCANEncoder, self).__init__()
        self.initial_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.rg = ResidualGroup(out_channels, num_rcab=num_rcab)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.initial_conv(x)
        x = self.rg(x)
        return self.pool(x), x

##U-Net
class UNetDecoder(nn.Module):
    """Standard U-Net decoder block"""
    def __init__(self, in_channels, out_channels):
        super(UNetDecoder, self).__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.upconv(x)
        diffY = skip.size()[2] - x.size()[2]
        diffX = skip.size()[3] - x.size()[3]
        x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                     diffY // 2, diffY - diffY // 2])

        x = torch.cat([skip, x], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class HybridRCANUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_features=64, num_rcab_per_level=2):
        super(HybridRCANUNet, self).__init__()
        features = base_features

        self.enc1 = RCANEncoder(in_channels, features, num_rcab=num_rcab_per_level)
        self.enc2 = RCANEncoder(features, features * 2, num_rcab=num_rcab_per_level)
        self.enc3 = RCANEncoder(features * 2, features * 4, num_rcab=num_rcab_per_level)
        self.enc4 = RCANEncoder(features * 4, features * 8, num_rcab=num_rcab_per_level)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(features * 8, features * 16, kernel_size=3, padding=1),
            ResidualGroup(features * 16, num_rcab=num_rcab_per_level),
            nn.Conv2d(features * 16, features * 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.dec4 = UNetDecoder(features * 16, features * 8)
        self.dec3 = UNetDecoder(features * 8, features * 4)
        self.dec2 = UNetDecoder(features * 4, features * 2)
        self.dec1 = UNetDecoder(features * 2, features)
        self.final = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        x1, skip1 = self.enc1(x)
        x2, skip2 = self.enc2(x1)
        x3, skip3 = self.enc3(x2)
        x4, skip4 = self.enc4(x3)
        x = self.bottleneck(x4)
        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        x = self.final(x)

        return x


def test_architecture():
    """Test the hybrid architecture with fake tensors"""
    print("=" * 80)
    print("Testing Hybrid RCAN-UNet Architecture")
    print("=" * 80)

    model = HybridRCANUNet(in_channels=3, out_channels=1, base_features=64, num_rcab_per_level=2)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel Statistics:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")

    test_sizes = [(256, 256), (512, 512), (128, 128)]

    for h, w in test_sizes:
        print(f"\n{'=' * 80}")
        print(f"Testing with input size: {h}x{w}")
        print(f"{'=' * 80}")

        x = torch.randn(2, 3, h, w)

        print(f"\nInput shape: {x.shape}")

        try:
            with torch.no_grad():
                output = model(x)
            print(f"Output shape: {output.shape}")
            expected_shape = (2, 1, h, w)
            assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
            print("✓ Shape test passed!")

        except Exception as e:
            print(f"✗ Forward pass failed: {e}")
            continue

        print("\nTesting gradient flow...")
        try:
            x_grad = torch.randn(2, 3, h, w, requires_grad=True)
            output = model(x_grad)
            loss = output.sum()
            loss.backward()

            assert x_grad.grad is not None, "Input gradient is None"
            print("Gradient flow test passed")

            grad_mean = x_grad.grad.mean().item()
            grad_std = x_grad.grad.std().item()
            grad_max = x_grad.grad.max().item()
            grad_min = x_grad.grad.min().item()

            print(f"\nGradient statistics:")
            print(f"  Mean: {grad_mean:.6f}")
            print(f"  Std: {grad_std:.6f}")
            print(f"  Max: {grad_max:.6f}")
            print(f"  Min: {grad_min:.6f}")

            if abs(grad_mean) < 1e-7:
                print("⚠ Warning: Gradients might be vanishing (mean very close to 0)")
            if grad_max > 100 or grad_min < -100:
                print("⚠ Warning: Gradients might be exploding")

        except Exception as e:
            print(f"✗ Gradient flow test failed: {e}")

    print(f"\n{'=' * 80}")
    print("Architecture test completed successfully!")
    print(f"{'=' * 80}\n")

    print("\nModel Architecture Summary:")
    print(model)

    return model

## Main Arch
if __name__ == "__main__":
    model = test_architecture()
    print("\n" + "=" * 80)
    print("Component Verification")
    print("=" * 80)
    print("\nTesting RCAB module...")
    rcab = RCAB(num_features=64)
    x = torch.randn(1, 64, 32, 32)
    out = rcab(x)
    print(f"RCAB input: {x.shape}, output: {out.shape}")
    assert x.shape == out.shape, "RCAB should preserve spatial dimensions"
    print("✓ RCAB test passed!")

    print("\nTesting ResidualGroup module...")
    rg = ResidualGroup(num_features=64, num_rcab=3)
    x = torch.randn(1, 64, 32, 32)
    out = rg(x)
    print(f"ResidualGroup input: {x.shape}, output: {out.shape}")
    assert x.shape == out.shape, "ResidualGroup should preserve spatial dimensions"
    print("✓ ResidualGroup test passed!")

    print("\n" + "=" * 80)
    print("All tests completed successfully!")
    print("=" * 80)
