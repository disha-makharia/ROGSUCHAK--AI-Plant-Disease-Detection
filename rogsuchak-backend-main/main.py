import os
import io
import torch
import gdown
import timm
import requests
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms, datasets
from PIL import Image

# =============================
# 1 Initialize FastAPI app
# =============================
app = FastAPI(title="Plant Disease Detection API", version="1.0")

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
# 2 Device setup
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("✅ Using device:", device)

# =============================
# 3 Download model if missing
# =============================

model_path = "best_convnextv2_tiny_full.pth"

dropbox_url = "https://www.dropbox.com/scl/fi/c5llj3coqeqd19nv88955/best_convnextv2_tiny_full.pth?rlkey=bguy5qy8yb2hu9q5swmcpxzdt&st=qekh3q2z&dl=1"

if not os.path.exists(model_path):
    print("📥 Downloading model from Dropbox...")

    r = requests.get(dropbox_url)
    if r.status_code == 200:
        with open(model_path, "wb") as f:
            f.write(r.content)
        print("✅ Model downloaded successfully!")
    else:
        raise FileNotFoundError("❌ Model download FAILED. Check Dropbox link or permissions.")

# Safe load fix
torch.serialization.add_safe_globals([timm.models.convnext.ConvNeXt])

# Load model
model = torch.load(model_path, map_location=device, weights_only=False)
model.eval()
print("✅ Model loaded successfully!")

# =============================
# 4 Load class names
# =============================
data_dir = "./Dataset"

if not os.path.exists(data_dir):
    raise FileNotFoundError("❌ Dataset folder not found. Include class folder names only.")

full_dataset = datasets.ImageFolder(data_dir)
class_names = full_dataset.classes
num_classes = len(class_names)
print(f"✅ Found {num_classes} classes.")

# =============================
# 5 Image preprocessing
# =============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =============================
# 6 Prediction API
# =============================
@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
            _, pred = torch.max(outputs, 1)

        predicted_class = class_names[pred.item()]

        return {"status": "success", "prediction": predicted_class}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =============================
# 7 Root route
# =============================
@app.get("/")
def root():
    return {"message": "🌿 Plant Disease Detection API is running!"}
