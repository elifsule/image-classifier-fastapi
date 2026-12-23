import cv2
import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet50

MODEL_PATH = "model/detector.pth"

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ObjectDetector(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.base = resnet50()
        n = self.base.fc.in_features
        self.base.fc = nn.Identity()
        self.regressor = nn.Sequential(
            nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(n, 512), nn.ReLU(), nn.Dropout(),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(),
            nn.Linear(512, num_classes))

    def forward(self, x):
        features = self.base(x)
        return self.regressor(features), self.classifier(features)


checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
model = ObjectDetector(len(classes))
model.load_state_dict(checkpoint["state_dict"])
model.eval()


def predict(data: bytes) -> dict:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError("Invalid image file")

    height, width = image.shape[:2]
    image = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (224, 224))

    with torch.inference_mode():
        box, logits = model(transform(image).unsqueeze(0))

    confidence, index = logits.softmax(dim=1)[0].max(dim=0)
    x1, y1, x2, y2 = box[0].tolist()
    return {
        "class": classes[index.item()],
        "confidence": round(confidence.item(), 4),
        "bbox": {
            "x1": round(x1 * width), "y1": round(y1 * height),
            "x2": round(x2 * width), "y2": round(y2 * height),
        },
    }
