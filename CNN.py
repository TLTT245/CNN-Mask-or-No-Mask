# ============================
# Import thư viện
# ============================
import pandas as pd
import numpy as np
from skimage.io import imread
from skimage.transform import rotate, resize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import torch
from torch import nn
from torch.optim import Adam

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================
# 1️⃣ Đọc dữ liệu & xử lý ảnh
# ============================
train = pd.read_csv('D:/Trung_ML/Mask_Classifier/csv/mask.csv')

def load_image(img_name):
    img = imread('images/' + img_name)
    img = resize(img / 255.0, (3, 224, 224), mode='constant', anti_aliasing=True)
    return img

train_x = np.array([load_image(n) for n in train['image_names']])
train_y = train['mask_or_not'].values.astype(int)

# Tách train/test
train_x, test_x, train_y, test_y = train_test_split(train_x, train_y, test_size=0.2, random_state=13, stratify=train_y)
print(f"Trước Augmentation: Train={len(train_x)} | Test={len(test_x)}")

# ============================
# 2️⃣ Image Augmentation
# ============================
aug_x, aug_y = [], []
for i, img in enumerate(train_x):
    aug_x += [img, rotate(img, 45, mode='wrap'), np.fliplr(img)]
    aug_y += [train_y[i]] * 3

train_x, train_y = np.array(aug_x), np.array(aug_y)
print(f"Sau Augmentation: Train={len(train_x)} | Test={len(test_x)}")

# ============================
# 3️⃣ Chuyển sang Tensor
# ============================
def to_tensor(x, y):
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    return x, y

train_x, train_y = to_tensor(train_x, train_y)
test_x, test_y = to_tensor(test_x, test_y)

# ============================
# 4️⃣ Định nghĩa mô hình CNN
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
# 5️⃣ Huấn luyện mô hình
# ============================
model = Net().to(device)
optimizer = Adam(model.parameters(), lr=7.5e-5)
criterion = nn.CrossEntropyLoss()
batch_size = 32
epochs = 5

def run_epoch(x, y, train_mode=True):
    model.train() if train_mode else model.eval()
    total_loss, preds, labels = [], [], []
    indices = torch.randperm(x.size(0))

    for i in range(0, len(indices), batch_size):
        batch_idx = indices[i:i+batch_size]
        bx, by = x[batch_idx].to(device), y[batch_idx].to(device)
        if train_mode:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train_mode):
            out = model(bx)
            loss = criterion(out, by)
            if train_mode:
                loss.backward()
                optimizer.step()
        total_loss.append(loss.item())
        preds.append(torch.argmax(out, dim=1).cpu().numpy())
        labels.append(by.cpu().numpy())

    acc = np.mean([accuracy_score(l, p) for l, p in zip(labels, preds)])
    return np.mean(total_loss), acc

for epoch in range(1, epochs + 1):
    loss, acc = run_epoch(train_x, train_y, train_mode=True)
    print(f"Epoch {epoch:02d}: Loss={loss:.4f} | Train Acc={acc:.4f}")

# ============================
# 6️⃣ Đánh giá trên tập test
# ============================
test_loss, test_acc = run_epoch(test_x, test_y, train_mode=False)
print(f"Test Accuracy: {test_acc:.4f}")

# ============================
# 7️⃣ Lưu & Dự đoán ảnh mới
# ============================
torch.save(model.state_dict(), 'CNN-model.pth')

def predict_image(img_path):
    img = imread(img_path)
    img = resize(img / 255.0, (3, 224, 224), mode='constant', anti_aliasing=True)
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(img)
        pred = torch.argmax(out, dim=1).item()
    print(f"Kết quả dự đoán: {'Có khẩu trang' if pred==1 else 'Không khẩu trang'}")

predict_image('D:/Trung_ML/images/500.jpg')