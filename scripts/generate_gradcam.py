import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.datasets import ImageFolder


def parse_args():
    parser = argparse.ArgumentParser(description='Generate Grad-CAM visualizations for a trained ResNet50 model.')
    parser.add_argument('--project-dir', default='.')
    parser.add_argument('--data-dir', default='data/cbis_ddsm_images_v2/val')
    parser.add_argument('--model-path', default='models/cnn_resnet50_cpu.pth')
    parser.add_argument('--out-dir', default='reports/gradcam')
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--max-images', type=int, default=8)
    return parser.parse_args()


def resolve_path(project_dir: Path, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else project_dir / path


def make_model(device: torch.device, model_path: Path):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model


def overlay_heatmap(rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    cmap = plt.get_cmap('jet')
    colored = cmap(heatmap)[..., :3]
    combined = (1 - alpha) * rgb + alpha * colored
    return np.clip(combined, 0.0, 1.0)


def main():
    args = parse_args()
    project_dir = Path(args.project_dir).resolve()
    data_dir = resolve_path(project_dir, args.data_dir)
    model_path = resolve_path(project_dir, args.model_path)
    out_dir = resolve_path(project_dir, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise SystemExit(f'data dir not found: {data_dir}')
    if not model_path.exists():
        raise SystemExit(f'model file not found: {model_path}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = make_model(device, model_path)

    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset = ImageFolder(str(data_dir), transform=transform)

    if len(dataset) == 0:
        raise SystemExit(f'no images found in: {data_dir}')

    target_layer = model.layer4[-1].conv3
    activations = []
    gradients = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    generated = 0
    for idx in range(min(args.max_images, len(dataset))):
        image_path, true_label = dataset.samples[idx]
        image = Image.open(image_path).convert('RGB')

        input_tensor = transform(image).unsqueeze(0).to(device)

        activations.clear()
        gradients.clear()
        model.zero_grad(set_to_none=True)

        logits = model(input_tensor)
        score = logits.squeeze()
        pred = int((torch.sigmoid(score) > 0.5).item())

        score.backward()

        if not activations or not gradients:
            continue

        acts = activations[0][0]
        grads = gradients[0][0]

        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(dim=0)
        cam = torch.relu(cam)
        cam -= cam.min()
        cam /= cam.max().clamp(min=1e-8)

        cam_img = Image.fromarray((cam.cpu().numpy() * 255).astype(np.uint8))
        cam_img = cam_img.resize((args.img_size, args.img_size), resample=Image.BILINEAR)
        cam_np = np.array(cam_img, dtype=np.float32) / 255.0

        rgb = np.array(image.resize((args.img_size, args.img_size)), dtype=np.float32) / 255.0
        over = overlay_heatmap(rgb, cam_np)

        label_name = dataset.classes[true_label]
        pred_name = dataset.classes[pred]

        fig = plt.figure(figsize=(10, 4))
        ax1 = fig.add_subplot(1, 3, 1)
        ax2 = fig.add_subplot(1, 3, 2)
        ax3 = fig.add_subplot(1, 3, 3)

        ax1.imshow(rgb)
        ax1.set_title('Original')
        ax1.axis('off')

        ax2.imshow(cam_np, cmap='jet')
        ax2.set_title('Grad-CAM')
        ax2.axis('off')

        ax3.imshow(over)
        ax3.set_title(f'True: {label_name} | Pred: {pred_name}')
        ax3.axis('off')

        fig.tight_layout()
        out_file = out_dir / f'gradcam_{idx}.png'
        fig.savefig(out_file, dpi=150)
        plt.close(fig)
        generated += 1

    h1.remove()
    h2.remove()

    print(f'Grad-CAM generated: {generated} image(s) in {out_dir}')


if __name__ == '__main__':
    main()
