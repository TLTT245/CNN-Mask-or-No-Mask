import torch
from torch import nn
from skimage.io import imread
from skimage.transform import resize
import numpy as np

# ============================
# 1️⃣ Khai báo lại kiến trúc model (phải trùng với lúc train)
# ============================
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32),
            nn.MaxPool2d(2), nn.Dropout(0.25),

            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64),
            nn.MaxPool2d(2), nn.Dropout(0.25),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(128),
            nn.MaxPool2d(2), nn.Dropout(0.25),

            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(128),
            nn.MaxPool2d(2), nn.Dropout(0.25),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 14 * 14, 512), nn.ReLU(), nn.Dropout(),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(),
            nn.Linear(256, 10), nn.ReLU(), nn.Dropout(),
            nn.Linear(10, 2)
        )

    def forward(self, x):
        x = self.cnn(x)
        return self.fc(x.view(x.size(0), -1))

# ============================
# 2️⃣ Tải model đã lưu
# ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Net().to(device)
model.load_state_dict(torch.load('CNN-model.pth', map_location=device))
model.eval()

# ============================
# 3️⃣ Hàm dự đoán ảnh
# ============================
# def predict_image(img_path):
#     img = imread(img_path)
#     img = resize(img / 255.0, (3, 224, 224), mode='constant', anti_aliasing=True)
#     img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(device)

#     with torch.no_grad():
#         output = model(img)
#         pred = torch.argmax(output, dim=1).item()
#         confidence = torch.softmax(output, dim=1)[0, pred].item()

#     label = 'Có khẩu trang 😷' if pred == 1 else 'Không khẩu trang 🚫'
#     print(f"Kết quả dự đoán: {label} (độ tin cậy: {confidence*100:.2f}%)")
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.transform import resize
import torch

def predict_image(img_path):
    # Đọc ảnh
    img = imread(img_path)
    img_resized = resize(img / 255.0, (3, 224, 224), mode='constant', anti_aliasing=True)
    img_tensor = torch.tensor(img_resized, dtype=torch.float32).unsqueeze(0).to(device)

    # Dự đoán
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        pred = torch.argmax(output, dim=1).item()
        confidence = torch.softmax(output, dim=1)[0, pred].item()

    # Kết quả
    label = 'Có khẩu trang 😷' if pred == 1 else 'Không khẩu trang 🚫'
    conf_percent = confidence * 100

    print(f"Kết quả dự đoán: {label} (Độ tin cậy: {conf_percent:.2f}%)")

    # Hiển thị ảnh kèm kết quả
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"{label}\nĐộ tin cậy: {conf_percent:.2f}%", fontsize=14, color=('green' if pred==1 else 'red'))
    plt.show()

# ============================
# 4️⃣ Gọi hàm dự đoán
# ============================
# predict_image('D:/Trung_ML/images/1.jpg')
predict_image('D:/Trung_ML/khautrang2.png')
