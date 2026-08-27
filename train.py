import os
import time
import copy
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report

# 1. SETTINGS
IMAGE_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001

DATA_DIR = "data/seg_train"
TEST_DIR = "data/seg_test"

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)

# 2. IMAGE PREPROCESSING
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 3. LOAD DATASET
full_dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=transform
)

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

class_names = full_dataset.classes
NUM_CLASSES = len(class_names)

print("\nClasses:")
print(class_names)

print("Total training images:", len(full_dataset))
print("Total test images:", len(test_dataset))

# 4. TRAIN / VALIDATION SPLIT
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

generator = torch.Generator().manual_seed(42)

train_dataset, val_dataset = random_split(
    full_dataset,
    [train_size, val_size],
    generator=generator
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# 5. ANN MODEL
class ANNModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Flatten(),

            nn.Linear(150 * 150 * 3, 256),
            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        return self.network(x)
    
# 6. CNN MODEL
class CNNModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Dropout(0.25)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 18 * 18, 256),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x

# 7. COUNT PARAMETERS
def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

# 8. TRAINING FUNCTION
def train_model(model, model_name):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    best_accuracy = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    start_time = time.time()

    for epoch in range(EPOCHS):

        #-------------------------------
        # TRAIN
        # -------------------------------

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total


        # -------------------------------
        # VALIDATION
        # -------------------------------

        model.eval()

        val_loss_total = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss_total += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)

                val_total += labels.size(0)

                val_correct += (
                    predicted == labels
                ).sum().item()

        val_loss = val_loss_total / val_total
        val_acc = val_correct / val_total


        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)


        if val_acc > best_accuracy:

            best_accuracy = val_acc

            best_weights = copy.deepcopy(
                model.state_dict()
            )


        print(
            f"{model_name} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )


    training_time = time.time() - start_time

    model.load_state_dict(best_weights)

    torch.save(
        model.state_dict(),
        f"{OUTPUT_DIR}/{model_name.lower()}_model.pth"
    )

    print(
        f"\n{model_name} Training Time: "
        f"{training_time:.2f} seconds"
    )

    return model, history, training_time

# 9. TRAIN ANN
print("\n==============================")
print("TRAINING ANN")
print("==============================")

ann = ANNModel()

print(
    "ANN Trainable Parameters:",
    count_parameters(ann)
)

ann, ann_history, ann_time = train_model(
    ann,
    "ANN"
)

# 10. TRAIN CNN
print("\n==============================")
print("TRAINING CNN")
print("==============================")

cnn = CNNModel()

print(
    "CNN Trainable Parameters:",
    count_parameters(cnn)
)

cnn, cnn_history, cnn_time = train_model(
    cnn,
    "CNN"
)

# 11. TEST EVALUATION
def evaluate_model(model, name):

    model.eval()

    all_predictions = []
    all_labels = []

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

            all_predictions.extend(
                predicted.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = correct / total

    print(
        f"\n{name} Test Accuracy: "
        f"{accuracy:.4f}"
    )

    print(
        "\nClassification Report:"
    )

    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=class_names
        )
    )

    # Confusion Matrix

    cm = confusion_matrix(
        all_labels,
        all_predictions
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.title(
        f"{name} Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{name.lower()}_confusion_matrix.png"
    )

    plt.close()

    return accuracy


ann_accuracy = evaluate_model(
    ann,
    "ANN"
)

cnn_accuracy = evaluate_model(
    cnn,
    "CNN"
)

# 12. ACCURACY AND LOSS GRAPHS
plt.figure(figsize=(8, 5))

plt.plot(
    ann_history["train_acc"],
    label="ANN Train"
)

plt.plot(
    ann_history["val_acc"],
    label="ANN Validation"
)

plt.plot(
    cnn_history["train_acc"],
    label="CNN Train"
)

plt.plot(
    cnn_history["val_acc"],
    label="CNN Validation"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.title(
    "ANN vs CNN Accuracy"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/accuracy_comparison.png"
)

plt.close()

# 13. LOSS GRAPH
plt.figure(figsize=(8, 5))

plt.plot(
    ann_history["train_loss"],
    label="ANN Train"
)

plt.plot(
    ann_history["val_loss"],
    label="ANN Validation"
)

plt.plot(
    cnn_history["train_loss"],
    label="CNN Train"
)

plt.plot(
    cnn_history["val_loss"],
    label="CNN Validation"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title(
    "ANN vs CNN Loss"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/loss_comparison.png"
)

plt.close()

# 14. FINAL COMPARISON
comparison = {

    "ANN Accuracy": ann_accuracy,

    "CNN Accuracy": cnn_accuracy,

    "ANN Training Time": ann_time,

    "CNN Training Time": cnn_time,

    "ANN Parameters":
        count_parameters(ann),

    "CNN Parameters":
        count_parameters(cnn)
}


print("\n===================================")
print("FINAL COMPARISON")
print("===================================")

for key, value in comparison.items():

    print(
        f"{key}: {value}"
    )


# Save results

with open(
    f"{OUTPUT_DIR}/results.json",
    "w"
) as f:

    json.dump(
        comparison,
        f,
        indent=4
    )


print(
    "\nProject training completed successfully!"
)

print(
    "Check the outputs folder."
)