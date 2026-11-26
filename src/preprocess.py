import cv2
import numpy as np
from PIL import Image

def preprocess_image(image_path: str, size: tuple = (224, 224)) -> Image.Image:
    """
    Wczytuje obraz, usuwa szumy, poprawia kontrast lokalny (CLAHE)
    w przestrzeni LAB i skaluje do zadanego rozmiaru.
    """
    # 1. Wczytanie obrazu w BGR
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Nie można wczytać obrazu: {image_path}")

    # 2. Zmiana rozmiaru
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    # 3. Redukcja szumu z zachowaniem krawędzi (plam/pleśni)
    img = cv2.bilateralFilter(img, d=5, sigmaColor=50, sigmaSpace=50)

    # 4. Poprawa kontrastu metodą CLAHE na kanale jasności (L w LAB)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    enhanced_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # 5. Konwersja do RGB i formatu PIL dla PyTorch
    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(enhanced_rgb)