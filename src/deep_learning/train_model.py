import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

from cnn_model import EyeCNN
from eye_dataset import get_data_loaders


# ===== DEVICE =====
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(f"DEVICE : {device}")

# ===== DATA =====
train_loader, val_loader, test_loader, classes = (
    get_data_loaders()
)

# ===== MODEL =====
model = EyeCNN().to(device)

# ===== LOSS =====
criterion = nn.CrossEntropyLoss()

# ===== OPTIMIZER =====
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# ===== BEST MODEL TRACKING =====
best_val_accuracy = 0

# ===== TRAINING =====
epochs = 10

for epoch in range(epochs):

    # ================= TRAIN =================
    model.train()

    running_loss = 0
    correct = 0
    total = 0

    progress_bar = tqdm(train_loader)

    for images, labels in progress_bar:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total

        progress_bar.set_description(f"Epoch {epoch+1}")
        progress_bar.set_postfix(
            loss=loss.item(),
            accuracy=accuracy
        )

    print(
        f"\nEpoch [{epoch+1}/{epochs}] "
        f"Train Loss: {running_loss:.4f} "
        f"Train Acc: {accuracy:.2f}%"
    )

    # ================= VALIDATION =================
    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (
                predicted == labels
            ).sum().item()

    val_accuracy = 100 * val_correct / val_total

    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    # ===== SAVE BEST MODEL =====
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "best_eye_cnn_model.pth"
        )

        print("BEST MODEL SAVED")

# ================= TESTING =================
print("\n===== TESTING MODEL =====")

model.load_state_dict(
    torch.load("best_eye_cnn_model.pth")
)

model.eval()

test_correct = 0
test_total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        test_total += labels.size(0)
        test_correct += (
            predicted == labels
        ).sum().item()

test_accuracy = 100 * test_correct / test_total

print(f"\nFINAL TEST ACCURACY: {test_accuracy:.2f}%")