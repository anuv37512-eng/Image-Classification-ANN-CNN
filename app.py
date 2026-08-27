import streamlit as st
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms


# ============================================================
# 1. PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="Image Classification",
    page_icon="🖼️",
    layout="centered"
)


# ============================================================
# 2. TITLE
# ============================================================

st.title("🖼️ Image Classification Using CNN")

st.write(
    "Upload an image and the CNN model will predict "
    "its category."
)

st.write(
    "Classes: Buildings, Forest, Glacier, "
    "Mountain, Sea and Street"
)


# ============================================================
# 3. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# 4. CNN MODEL
# IMPORTANT:
# This architecture must be same as train.py
# ============================================================

class CNNModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),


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
# 5. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = CNNModel()

    model.load_state_dict(
        torch.load(
            "outputs/cnn_model.pth",
            map_location=device
        )
    )

    model.to(device)

    model.eval()

    return model


model = load_model()


# ============================================================
# 6. CLASS NAMES
# ============================================================

classes = [
    "Buildings",
    "Forest",
    "Glacier",
    "Mountain",
    "Sea",
    "Street"
]


# ============================================================
# 7. IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (150, 150)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 8. IMAGE UPLOADER
# ============================================================

uploaded_file = st.file_uploader(
    "Upload an image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


# ============================================================
# 9. PREDICTION
# ============================================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")


    # Display uploaded image

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )


    # Convert image to tensor

    input_image = transform(
        image
    ).unsqueeze(0)


    input_image = input_image.to(device)


    # Prediction

    with torch.no_grad():

        output = model(
            input_image
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )


    # Get prediction

    predicted_class = classes[
        predicted.item()
    ]


    confidence_value = (
        confidence.item() * 100
    )


    # ========================================================
    # 10. DISPLAY RESULT
    # ========================================================

    st.success(
        f"Prediction: {predicted_class}"
    )


    st.info(
        f"Confidence: {confidence_value:.2f}%"
    )


    # ========================================================
    # 11. SHOW ALL CLASS PROBABILITIES
    # ========================================================

    st.subheader(
        "Class Probabilities"
    )


    for i, class_name in enumerate(classes):

        probability = (
            probabilities[0][i].item() * 100
        )

        st.write(
            f"{class_name}: "
            f"{probability:.2f}%"
        )

        st.progress(
            probability / 100
        )