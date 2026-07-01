import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from pathlib import Path
import json
import argparse
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT_DIR / 'data' / 'cbis_ddsm_images_v2'
TRAIN_DIR = DATA_ROOT / 'train'
VAL_DIR = DATA_ROOT / 'val'
REPORT_DIR = ROOT_DIR / 'reports'
MODELS_DIR = ROOT_DIR / 'models'
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def parse_args():
    parser = argparse.ArgumentParser(description='Train CNN (ResNet50) for binary mammography classification.')
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=6)
    return parser.parse_args()


args = parse_args()

IMG_SIZE = args.img_size
BATCH_SIZE = args.batch_size
EPOCHS = args.epochs
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if not TRAIN_DIR.exists():
    raise SystemExit(f'train dir not found: {TRAIN_DIR}')

transform_train = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
transform_val = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

train_ds = ImageFolder(TRAIN_DIR, transform=transform_train)
if VAL_DIR.exists():
    val_ds = ImageFolder(VAL_DIR, transform=transform_val)
else:
    # fallback when only a train folder is available
    n = len(train_ds)
    n_train = int(0.8*n)
    train_ds, val_ds = torch.utils.data.random_split(train_ds, [n_train, n-n_train], generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# model
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
# replace final layer
model.fc = nn.Linear(model.fc.in_features, 1)
model = model.to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}
best_val_loss = float('inf')
best_epoch = -1
best_model_path = MODELS_DIR / 'cnn_resnet50_best.pth'

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in train_loader:
        imgs = imgs.to(DEVICE)
        labels = labels.unsqueeze(1).float().to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()*imgs.size(0)
        preds = (torch.sigmoid(outputs) > 0.5).int()
        correct += (preds.cpu().numpy() == labels.cpu().numpy().astype(int)).sum()
        total += imgs.size(0)
    train_loss = running_loss/total
    train_acc = correct/total

    # val
    model.eval()
    vloss = 0.0
    vcorrect = 0
    vtotal = 0
    y_true = []
    y_pred = []
    y_score = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.unsqueeze(1).float().to(DEVICE)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            vloss += loss.item()*imgs.size(0)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).int()
            vcorrect += (preds.cpu().numpy() == labels.cpu().numpy().astype(int)).sum()
            vtotal += imgs.size(0)
            y_true.extend(labels.cpu().numpy().astype(int).ravel().tolist())
            y_pred.extend(preds.cpu().numpy().ravel().tolist())
            y_score.extend(probs.cpu().numpy().ravel().tolist())
    val_loss = vloss/vtotal
    val_acc = vcorrect/vtotal
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_acc'].append(train_acc)
    history['val_acc'].append(val_acc)
    print(f'Epoch {epoch+1}/{EPOCHS} train_loss={train_loss:.4f} val_loss={val_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}')

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1
        torch.save(model.state_dict(), best_model_path)

# save model
torch.save(model.state_dict(), MODELS_DIR/'cnn_resnet50_cpu.pth')
with open(REPORT_DIR/'cnn_history_pytorch.json','w') as f:
    json.dump({k:[float(x) for x in v] for k,v in history.items()}, f)

if best_model_path.exists():
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    print(f'Loaded best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.4f}).')

# evaluate best model on validation
model.eval()
y_true = []
y_pred = []
y_score = []
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(DEVICE)
        labels = labels.unsqueeze(1).float().to(DEVICE)
        outputs = model(imgs)
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).int()
        y_true.extend(labels.cpu().numpy().astype(int).ravel().tolist())
        y_pred.extend(preds.cpu().numpy().ravel().tolist())
        y_score.extend(probs.cpu().numpy().ravel().tolist())

# classification report
class_names = list(train_ds.dataset.classes) if hasattr(train_ds, 'dataset') else list(train_ds.classes)
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
cm = confusion_matrix(y_true, y_pred)

pd.DataFrame(report).to_json(REPORT_DIR/'cnn_classification_report.json', orient='columns')
pd.DataFrame(cm).to_csv(REPORT_DIR/'cnn_confusion_matrix.csv', index=False)

# ROC/AUC
fpr, tpr, _ = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}', linewidth=2)
plt.plot([0, 1], [0, 1], linestyle='--', linewidth=1)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - CNN ResNet50')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(REPORT_DIR / 'cnn_roc_curve.png', dpi=150)
plt.close()

with open(REPORT_DIR / 'cnn_metrics_summary.json', 'w', encoding='utf-8') as f:
    json.dump(
        {
            'model': 'resnet50',
            'best_epoch_by_val_loss': int(best_epoch) if best_epoch > 0 else None,
            'best_val_loss': float(best_val_loss) if best_epoch > 0 else None,
            'val_samples': int(len(y_true)),
            'roc_auc': float(roc_auc),
            'accuracy': float(np.mean(np.array(y_true) == np.array(y_pred)))
        },
        f,
        ensure_ascii=False,
        indent=2
    )

print('Training finished. Model and reports saved.')
