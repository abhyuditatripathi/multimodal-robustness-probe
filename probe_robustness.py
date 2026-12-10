"""
Lightweight cosine-similarity probe measuring embedding drift under Gaussian noise.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def main():
    torch.manual_seed(42)
    encoder = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32))
    x = torch.randn(16, 128)
    with torch.no_grad():
        z_clean = encoder(x)
        for sigma in [0.05, 0.1, 0.25, 0.5]:
            z_noisy = encoder(x + sigma * torch.randn_like(x))
            cos_sim = F.cosine_similarity(z_clean, z_noisy, dim=-1).mean().item()
            print(f"Noise sigma={sigma:.2f} -> Mean Cosine Similarity: {cos_sim:.4f}")


if __name__ == "__main__":
    main()
