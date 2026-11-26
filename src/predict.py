import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from preprocess import preprocess_image

def predict(image_path: str):
    checkpoint = torch.load("models/fruit_quality_mobilenetv2.pth", map_location="cpu")
    classes = checkpoint["classes"]

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img = preprocess_image(image_path)
    tensor = tf(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        conf, idx = torch.max(probs, 0)

    label = classes[idx.item()]
    status = "ZDATNE DO JEDZENIA" if label == "fresh" else "ZEPSUTE"
    print(f"Wynik: {status} ({label}) | Pewność: {conf.item()*100:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Użycie: python src/predict.py <sciezka_do_zdjecia>")
    else:
        predict(sys.argv[1])