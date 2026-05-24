from flask import Flask, request, render_template
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

app = Flask(__name__)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Load Model
def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 4)
    )
    model.load_state_dict(torch.load('project_1.pth', map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model

model = load_model()
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    if request.method == 'POST':
        file = request.files['image']
        image = Image.open(file).convert('RGB')
        image = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(image)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
        prediction = class_names[pred.item()]
        confidence = f"{conf.item()*100:.2f}%"
    return render_template('index.html',
                           prediction=prediction,
                           confidence=confidence)

if __name__ == '__main__':
    app.run(debug=True)