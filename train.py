import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image

import os
import time
import matplotlib.pyplot as plt

# ---------------------------
# Dataset
# ---------------------------
class DepthDataset(Dataset):
    def __init__(self, image_dir, depth_dir, transform_img=None, transform_depth=None):
        self.image_dir = image_dir
        self.depth_dir = depth_dir
        self.images = sorted(os.listdir(image_dir))
        self.depths = sorted(os.listdir(depth_dir))
        self.transform_img = transform_img
        self.transform_depth = transform_depth

        assert len(self.images) == len(self.depths), " Số ảnh và số depth map không khớp!"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        depth_path = os.path.join(self.depth_dir, self.depths[idx])

        image = Image.open(img_path).convert("RGB")
        depth = Image.open(depth_path).convert("L")

        if self.transform_img:
            image = self.transform_img(image)
        if self.transform_depth:
            depth = self.transform_depth(depth)

        return image, depth

# ---------------------------
# Model UNet + ResNet50 encoder
# ---------------------------
class UNetResNet50(nn.Module):
    def __init__(self, pretrained=True):
        super(UNetResNet50, self).__init__()
        base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        # base_model = UNetResNet50(pretrained=True)
        # base_model.load_state_dict(torch.load('./unet_resnet50.pth'))  # Load lại trọng số đã train
        
        self.base_layers = list(base_model.children())

        # Encoder
        self.enc1 = nn.Sequential(*self.base_layers[:3])   # conv1
        self.enc2 = nn.Sequential(*self.base_layers[3:5])  # layer1
        self.enc3 = self.base_layers[5]                    # layer2
        self.enc4 = self.base_layers[6]                    # layer3
        self.enc5 = self.base_layers[7]                    # layer4

        # Decoder
        # self.up1 = nn.ConvTranspose2d(2048, 1024, 2, stride=2)
        # self.up2 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        # self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        # self.up4 = nn.ConvTranspose2d(256, 64, 2, stride=2)

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(2048, 1024, 2, stride=2),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(1024, 512, 2, stride=2),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

        self.final = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)

        d1 = self.up1(e5) + e4
        d2 = self.up2(d1) + e3
        d3 = self.up3(d2) + e2
        d4 = self.up4(d3) + e1

        out = self.final(d4)
        return out

# ---------------------------
# Training
# ---------------------------
def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training trên:", device)

    # Data augmentation cho ảnh đầu vào
    transform_img = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
    ])

    # Depth map không nên augment quá nhiều, chỉ resize và flip giống ảnh nếu cần
    transform_depth = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])


    # Đặt seed để chia tách luôn giống nhau
    torch.manual_seed(42)

    dataset = DepthDataset(
        image_dir = "/Users/bemeo0808/Documents/pytorch-unet-resnet-50-encoder-master/300w_lp_converted/imagesLimit",
        depth_dir = "/Users/bemeo0808/Documents/pytorch-unet-resnet-50-encoder-master/300w_lp_converted/depthsLimit",
        transform_img=transform_img,
        transform_depth=transform_depth
    )
    # Chia 80% train, 20% val
    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    model = UNetResNet50(pretrained=True).to(device)
    # Nếu muốn load lại trọng số đã train trước đó:
    if os.path.exists("unet_resnet50.pth"):
        model.load_state_dict(torch.load("unet_resnet50.pth", map_location=device))
        print("Đã load trọng số đã train trước đó.")

    criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    # Scheduler giảm learning rate khi val loss không giảm
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    num_epochs = 10


    losses = []  # Lưu loss trung bình mỗi epoch
    total_start_time = time.time()
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        model.train()
        running_loss = 0.0
        for images, depths in train_loader:
            images, depths = images.to(device), depths.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            # resize depth để cùng shape với output (tránh lỗi broadcast)
            if outputs.shape != depths.shape:
                depths = nn.functional.interpolate(depths, size=outputs.shape[2:], mode="bilinear", align_corners=False)

            loss = criterion(outputs, depths)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        losses.append(avg_loss)

        # Đánh giá trên validation set
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, depths in val_loader:
                images, depths = images.to(device), depths.to(device)
                outputs = model(images)
                if outputs.shape != depths.shape:
                    depths = nn.functional.interpolate(depths, size=outputs.shape[2:], mode="bilinear", align_corners=False)
                loss = criterion(outputs, depths)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)

    # Cập nhật scheduler với val loss
    scheduler.step(avg_val_loss)

    epoch_end_time = time.time()
    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_loss:.8f}, Val Loss: {avg_val_loss:.8f}")
    print(f"Epoch {epoch+1} start: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(epoch_start_time))}, end: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(epoch_end_time))}, duration: {epoch_end_time - epoch_start_time:.2f}s")
    total_end_time = time.time()
    print(f"Tổng thời gian train: {total_end_time - total_start_time:.2f}s")

    torch.save(model.state_dict(), "unet_resnet50.pth")
    print("Model đã được lưu tại unet_resnet50.pth")

    # Vẽ biểu đồ loss sau khi train xong
    plt.figure()
    plt.plot(range(1, num_epochs + 1), losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss per Epoch')
    plt.grid()
    plt.show()

if __name__ == "__main__":
    train_model()
