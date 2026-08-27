import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


# ============================================================
# 1. SETTINGS
# ============================================================

IMAGE_SIZE = 150

class_names = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# ============================================================
# 2. CNN MODEL
# IMPORTANT:
# This architecture MUST be exactly the same as train.py
# ============================================================

class CNNModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # Block 2
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # Block 3
            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Dropout(0.25)
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 18 * 18,
                256
            ),

            nn.ReLU(),

            # IMPORTANT:
            # This Dropout must be present
            nn.Dropout(0.5),

            nn.Linear(
                256,
                6
            )
        )


    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ============================================================
# 3. CREATE MODEL
# ============================================================

model = CNNModel()

model = model.to(DEVICE)


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

model_path = "outputs/cnn_model.pth"

print("\nLoading trained CNN model...")

model.load_state_dict(
    torch.load(
        model_path,
        map_location=DEVICE
    )
)

print("CNN model loaded successfully!")


# ============================================================
# 5. EVALUATION MODE
# ============================================================

model.eval()


# ============================================================
# 6. IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 7. ASK FOR IMAGE PATH
# ============================================================

print("\n===================================")
print("IMAGE CLASSIFICATION")
print("===================================")

image_path = input(
    "Enter image path: "
)


# ============================================================
# 8. OPEN IMAGE
# ============================================================

try:

    image = Image.open(
        image_path
    ).convert("RGB")

except Exception as e:

    print("\nError opening image!")
    print(e)

    exit()


# ============================================================
# 9. PREPROCESS IMAGE
# ============================================================

image_tensor = transform(
    image
)

image_tensor = image_tensor.unsqueeze(0)

image_tensor = image_tensor.to(DEVICE)


# ============================================================
# 10. PREDICTION
# ============================================================

with torch.no_grad():

    output = model(
        image_tensor
    )

    probabilities = torch.softmax(
        output,
        dim=1
    )

    confidence, predicted = torch.max(
        probabilities,
        1
    )


# ============================================================
# 11. DISPLAY RESULT
# ============================================================

predicted_class = class_names[
    predicted.item()
]

confidence_value = (
    confidence.item() * 100
)


print("\n===================================")
print("PREDICTION RESULT")
print("===================================")

print(
    "Predicted Class:",
    predicted_class
)

print(
    "Confidence:",
    f"{confidence_value:.2f}%"
)

print("===================================")