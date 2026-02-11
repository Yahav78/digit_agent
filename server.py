import io
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from dataclasses import dataclass
from typing import List, Callable, Tuple


# --- 1. Model Architecture (Must match exactly what we trained) ---
@dataclass
class LayerSpec:
    out_dim: int
    activation: Callable[[torch.Tensor], torch.Tensor] = F.relu
    dropout: float = 0.0
    batch_norm: bool = True
    weight_decay: float = 0.0


@dataclass
class ModelConfig:
    input_dim: Tuple[int, int, int] = (1, 28, 28)
    num_classes: int = 10
    layers: List[LayerSpec] = None


class MLPFromConfig(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        flat_dim = config.input_dim[0] * config.input_dim[1] * config.input_dim[2]
        self.layers_specs = config.layers
        layers = []
        prev_dim = flat_dim

        for i, spec in enumerate(config.layers):
            layers.append(nn.Linear(prev_dim, spec.out_dim))
            if spec.batch_norm:
                layers.append(nn.BatchNorm1d(spec.out_dim))
            if spec.dropout > 0:
                layers.append(nn.Dropout(spec.dropout))
            layers.append(spec.activation())
            prev_dim = spec.out_dim

        self.final_linear = nn.Linear(prev_dim, config.num_classes)
        layers.append(self.final_linear)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.net(x)


# --- 2. Initialize FastAPI and Load Model ---
app = FastAPI(title="Digit Recognizer Agent")

# Allow React app to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace "*" with your React app's URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The optimal configuration we trained on
optimal_layers = [
    LayerSpec(out_dim=1024, activation=nn.ReLU, dropout=0.4, batch_norm=True, weight_decay=1e-3),
    LayerSpec(out_dim=512, activation=nn.ReLU, dropout=0.4, batch_norm=True, weight_decay=1e-3),
    LayerSpec(out_dim=256, activation=nn.ReLU, dropout=0.4, batch_norm=True, weight_decay=1e-3),
    LayerSpec(out_dim=128, activation=nn.ReLU, dropout=0.4, batch_norm=True, weight_decay=1e-3)
]

# Instantiate and load weights
model = MLPFromConfig(ModelConfig(layers=optimal_layers)).to(DEVICE)
# We use map_location to ensure it loads even if you don't have a GPU locally
model.load_state_dict(torch.load("mnist_best_model.pt", map_location=DEVICE))
model.eval()  # Set model to evaluation mode

# --- 3. Image Preprocessing Pipeline ---
# This exactly matches the normalization from training
preprocess = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# --- 4. API Endpoints ---
@app.get("/")
def read_root():
    return {"message": "Digit Recognizer Agent is alive!"}


@app.post("/predict")
async def predict_digit(file: UploadFile = File(...)):
    try:
        # Read the image sent by the React frontend
        image_bytes = await file.read()

        # Open image and convert to grayscale (L)
        image = Image.open(io.BytesIO(image_bytes)).convert("L")

        # Invert colors if necessary (MNIST is white digits on black background)
        # Most users draw black on white, so we invert it for the model
        import PIL.ImageOps
        image = PIL.ImageOps.invert(image)

        # Preprocess the image to fit the model's expected input
        input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)  # Add batch dimension

        # Make the prediction
        with torch.no_grad():
            output = model(input_tensor)
            prediction = output.argmax(1).item()

            # (Optional) Get confidence percentages
            probabilities = F.softmax(output, dim=1)[0]
            confidence = probabilities[prediction].item() * 100

        return {
            "predicted_digit": prediction,
            "confidence": f"{confidence:.2f}%"
        }

    except Exception as e:
        return {"error": str(e)}