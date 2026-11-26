import os, shutil, random, kagglehub

print("Pobieram zbiór danych z Kaggle (może to potrwać ok. 1 minuty)...")
path = kagglehub.dataset_download("sriramr/fruits-fresh-and-rotten-for-classification")

fresh_imgs, rotten_imgs = [], []
for root, _, files in os.walk(path):
    folder = os.path.basename(root).lower()
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            full_path = os.path.join(root, f)
            if "fresh" in folder:
                fresh_imgs.append(full_path)
            elif "rotten" in folder:
                rotten_imgs.append(full_path)

random.shuffle(fresh_imgs)
random.shuffle(rotten_imgs)

def copy_files(files, dest, limit):
    os.makedirs(dest, exist_ok=True)
    for i, src in enumerate(files[:limit]):
        shutil.copy(src, os.path.join(dest, f"img_{i}.png"))

# Kopiujemy 150 zdjęć do treningu i 40 do walidacji (dla każdej klasy)
copy_files(fresh_imgs[:150], "data/train/fresh", 150)
copy_files(fresh_imgs[150:190], "data/val/fresh", 40)
copy_files(rotten_imgs[:150], "data/train/rotten", 150)
copy_files(rotten_imgs[150:190], "data/val/rotten", 40)

print(f"Gotowe! Train fresh: {len(os.listdir('data/train/fresh'))}, Train rotten: {len(os.listdir('data/train/rotten'))}")
