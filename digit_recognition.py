"""
Handwritten Digit Recognition using CNN trained on MNIST dataset.

This script:
1. Defines a Convolutional Neural Network (CNN) model
2. Trains it on the MNIST dataset (28x28 grayscale images of digits 0-9)
3. Evaluates accuracy on test set
4. Demonstrates prediction on sample images
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless environments
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# ─────────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────────
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Using device: {DEVICE}")

# ─────────────────────────────────────────────
# 2. Data Loading (MNIST)
# ─────────────────────────────────────────────
# Normalize images: mean=0.1307, std=0.3081 (MNIST statistics)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

print("Downloading/loading MNIST dataset...")
train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Training samples : {len(train_dataset):,}")
print(f"Test samples     : {len(test_dataset):,}")

# ─────────────────────────────────────────────
# 3. CNN Model Definition
# ─────────────────────────────────────────────
class DigitCNN(nn.Module):
    """
    A simple CNN for handwritten digit classification.

    Architecture:
        Conv1 (1→32, 3×3) → ReLU → MaxPool(2×2)
        Conv2 (32→64, 3×3) → ReLU → MaxPool(2×2)
        Flatten
        FC1 (64*5*5 → 128) → ReLU → Dropout(0.5)
        FC2 (128 → 10)      ← 10 digit classes (0–9)
    """
    def __init__(self):
        super(DigitCNN, self).__init__()

        # First convolutional block
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)

        # Second convolutional block
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)

        # Fully connected layers
        # After two 2×2 max-pools: 28 → 14 → 7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        # Block 1: conv → relu → pool  (28×28 → 14×14)
        x = self.pool(self.relu(self.conv1(x)))
        # Block 2: conv → relu → pool  (14×14 → 7×7)
        x = self.pool(self.relu(self.conv2(x)))
        # Flatten for FC layers
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


model = DigitCNN().to(DEVICE)
print(f"\nModel architecture:\n{model}")
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {total_params:,}\n")

# ─────────────────────────────────────────────
# 4. Loss Function & Optimizer
# ─────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ─────────────────────────────────────────────
# 5. Training Loop
# ─────────────────────────────────────────────
def train_one_epoch(epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        # Print progress every 200 batches
        if (batch_idx + 1) % 200 == 0:
            print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} "
                  f"| Loss: {total_loss/(batch_idx+1):.4f} "
                  f"| Acc: {100.*correct/total:.2f}%")

    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def evaluate():
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(test_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


# ─── Run training ───
train_losses, train_accs = [], []
test_losses, test_accs   = [], []

print("=" * 60)
print("Starting training...")
print("=" * 60)

for epoch in range(NUM_EPOCHS):
    tr_loss, tr_acc = train_one_epoch(epoch)
    te_loss, te_acc = evaluate()

    train_losses.append(tr_loss)
    train_accs.append(tr_acc)
    test_losses.append(te_loss)
    test_accs.append(te_acc)

    print(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]")
    print(f"  Train  → Loss: {tr_loss:.4f}, Accuracy: {tr_acc:.2f}%")
    print(f"  Test   → Loss: {te_loss:.4f}, Accuracy: {te_acc:.2f}%")
    print("-" * 60)

print(f"\nFinal Test Accuracy: {test_accs[-1]:.2f}%")

# ─────────────────────────────────────────────
# 6. Save Training Curves
# ─────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

epochs_range = range(1, NUM_EPOCHS + 1)

ax1.plot(epochs_range, train_losses, 'b-o', label='Train Loss')
ax1.plot(epochs_range, test_losses,  'r-o', label='Test Loss')
ax1.set_title('Loss over Epochs')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True)

ax2.plot(epochs_range, train_accs, 'b-o', label='Train Accuracy')
ax2.plot(epochs_range, test_accs,  'r-o', label='Test Accuracy')
ax2.set_title('Accuracy over Epochs')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=120)
print("\nTraining curves saved → training_curves.png")

# ─────────────────────────────────────────────
# 7. Save the Trained Model
# ─────────────────────────────────────────────
torch.save(model.state_dict(), 'digit_model.pth')
print("Model weights saved  → digit_model.pth")

# ─────────────────────────────────────────────
# 8. Visualise Predictions on Sample Test Images
# ─────────────────────────────────────────────
def predict_samples(n_samples=20):
    """Predict on n_samples random test images and save a result grid."""
    model.eval()

    # Grab one batch
    images, labels = next(iter(test_loader))
    images, labels = images[:n_samples], labels[:n_samples]

    with torch.no_grad():
        outputs  = model(images.to(DEVICE))
        probs    = torch.softmax(outputs, dim=1)
        conf, predicted = probs.max(1)

    # Plot grid
    cols = 5
    rows = (n_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 2.8))
    axes = axes.flatten()

    for i in range(n_samples):
        img = images[i].squeeze().numpy()
        true_lbl  = labels[i].item()
        pred_lbl  = predicted[i].item()
        confidence = conf[i].item() * 100

        axes[i].imshow(img, cmap='gray')
        color = 'green' if pred_lbl == true_lbl else 'red'
        axes[i].set_title(
            f"True: {true_lbl}  Pred: {pred_lbl}\n{confidence:.1f}% conf",
            color=color, fontsize=9
        )
        axes[i].axis('off')

    # Hide any unused subplots
    for j in range(n_samples, len(axes)):
        axes[j].axis('off')

    plt.suptitle("Handwritten Digit Recognition – Sample Predictions\n"
                 "(Green = correct, Red = wrong)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig('sample_predictions.png', dpi=120, bbox_inches='tight')
    print("Sample predictions saved → sample_predictions.png")

    # Print per-sample results to console
    print("\n--- Sample Prediction Results ---")
    print(f"{'#':<4} {'True':>5} {'Pred':>5} {'Conf':>8}  {'Result':>8}")
    print("-" * 38)
    correct_count = 0
    for i in range(n_samples):
        true_lbl  = labels[i].item()
        pred_lbl  = predicted[i].item()
        confidence = conf[i].item() * 100
        result = "OK" if pred_lbl == true_lbl else "WRONG"
        if pred_lbl == true_lbl:
            correct_count += 1
        print(f"{i+1:<4} {true_lbl:>5} {pred_lbl:>5} {confidence:>7.1f}%  {result:>8}")
    print("-" * 38)
    print(f"Sample accuracy: {correct_count}/{n_samples} = {100.*correct_count/n_samples:.1f}%\n")


predict_samples(n_samples=20)

# ─────────────────────────────────────────────
# 9. Per-class Accuracy Breakdown
# ─────────────────────────────────────────────
def per_class_accuracy():
    """Compute accuracy for each digit class (0–9)."""
    model.eval()
    class_correct = [0] * 10
    class_total   = [0] * 10

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            for true, pred in zip(labels, predicted):
                class_total[true] += 1
                if true == pred:
                    class_correct[true] += 1

    print("--- Per-class Accuracy (Test Set) ---")
    print(f"{'Digit':<8} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print("-" * 38)
    for digit in range(10):
        acc = 100. * class_correct[digit] / class_total[digit]
        print(f"  {digit:<6} {class_correct[digit]:>8} {class_total[digit]:>8} {acc:>9.2f}%")
    print("-" * 38)
    overall = 100. * sum(class_correct) / sum(class_total)
    print(f"  {'Overall':<6} {sum(class_correct):>8} {sum(class_total):>8} {overall:>9.2f}%")


per_class_accuracy()
print("\nDone! Check the output images:")
print("  • training_curves.png    – loss & accuracy over epochs")
print("  • sample_predictions.png – model predictions on 20 test samples")
