# Self-Pruning Neural Network
# This script implements a neural network that learns to prune its own weights
# during training using learnable gates and L1 sparsity regularization.

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import random
import matplotlib.pyplot as plt



# Reproducibility

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed()



# Prunable Linear Layer

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features, temperature=5.0):
        super().__init__()

        # Standard weight and bias
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Learnable gate scores (initialized high → start dense)
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features) * 2.0)

        self.temperature = temperature

    def forward(self, x):
        # Convert scores → gates in (0,1)
        gates = torch.sigmoid(self.gate_scores * self.temperature)

        # Element-wise masking of weights
        pruned_weight = self.weight * gates

        # Standard linear operation with masked weights
        return F.linear(x, pruned_weight, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores * self.temperature)



# Model Definition (MLP)

class PrunableNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = PrunableLinear(32 * 32 * 3, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        # Flatten CIFAR-10 image
        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x

    def get_all_gates(self):
        # Collect gates from all prunable layers
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates().view(-1))
        return torch.cat(gates)



# Sparsity Loss (L1)

def sparsity_loss(model):
    # L1 penalty on gates → encourages sparsity
    return model.get_all_gates().sum()



# Sparsity Metric

def compute_sparsity(model, threshold=1e-2):
    gates = model.get_all_gates().detach().cpu().numpy()
    pruned = np.sum(gates < threshold)
    total = len(gates)
    return (pruned / total) * 100



# Training Loop

def train(model, device, loader, optimizer, lambda_sparse):
    model.train()
    total_loss = 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()

        # Forward pass
        output = model(data)

        # Classification loss
        ce_loss = F.cross_entropy(output, target)

        # Sparsity regularization
        sp_loss = sparsity_loss(model)

        # Combined loss
        loss = ce_loss + lambda_sparse * sp_loss

        # Backpropagation
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)



# Evaluation

def test(model, device, loader):
    model.eval()
    correct = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)

            output = model(data)
            pred = output.argmax(dim=1)

            correct += pred.eq(target).sum().item()

    return correct / len(loader.dataset)



# Hard Pruned Evaluation

def test_with_hard_pruning(model, device, loader, threshold=1e-2):
    model.eval()
    correct = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)

            x = data.view(data.size(0), -1)

            # Manually apply hard pruning layer by layer
            for layer in [model.fc1, model.fc2, model.fc3]:
                gates = layer.get_gates()
                hard_gates = (gates > threshold).float()

                pruned_weight = layer.weight * hard_gates
                x = F.linear(x, pruned_weight, layer.bias)

                if layer != model.fc3:
                    x = F.relu(x)

            pred = x.argmax(dim=1)
            correct += pred.eq(target).sum().item()

    return correct / len(loader.dataset)



# Plot Gate Distribution

def plot_gates(model):
    gates = model.get_all_gates().detach().cpu().numpy()

    plt.hist(gates, bins=50)
    plt.title("Gate Value Distribution")
    plt.xlabel("Gate Value")
    plt.ylabel("Frequency")
    plt.savefig("gate_distribution.png")
    plt.close()



# Main Execution

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256)

    results = []

    #  experiments for different lambda values
    for lam in [1e-5, 1e-4, 1e-3]:
        print(f"\nRunning with lambda = {lam}\n")

        model = PrunableNet().to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        for epoch in range(10):
            loss = train(model, device, train_loader, optimizer, lam)
            acc = test(model, device, test_loader)
            sparsity = compute_sparsity(model)

            print(f"Epoch {epoch+1}: Loss={loss:.4f}, Acc={acc:.4f}, Sparsity={sparsity:.2f}%")

        final_acc = test(model, device, test_loader)
        hard_acc = test_with_hard_pruning(model, device, test_loader)
        sparsity = compute_sparsity(model)

        print(f"\nLambda: {lam}")
        print(f"Soft Accuracy: {final_acc:.4f}")
        print(f"Hard Accuracy: {hard_acc:.4f}")
        print(f"Sparsity: {sparsity:.2f}%")

        results.append((lam, final_acc, sparsity))

        plot_gates(model)

    #  summary table
    print("\nSummary:")
    print("Lambda | Accuracy | Sparsity (%)")
    for r in results:
        print(f"{r[0]:.0e} | {r[1]:.4f} | {r[2]:.2f}")


if __name__ == "__main__":
    main()