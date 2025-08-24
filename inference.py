import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from train import UNetResNet50  # import lại model từ train.py

def inference(model_path, input_image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetResNet50(pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    # Load ảnh input
    image = Image.open(input_image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Dự đoán depth
    with torch.no_grad():
        output = model(input_tensor)

    output = output.squeeze().cpu().numpy()

    # Hiển thị ảnh gốc và depth map
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    ax[0].imshow(image)
    ax[0].set_title("Input")
    ax[0].axis("off")

    output = output - output.min()
    output = output / (output.max() + 1e-8)
    ax[1].imshow(output, cmap="gray")  # dùng colormap đẹp
    ax[1].set_title("Predicted Depth")
    ax[1].axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    test_image = "300w_lp_converted/imagesLimit/00050.jpg"
    inference("unet_resnet50.pth", test_image)
