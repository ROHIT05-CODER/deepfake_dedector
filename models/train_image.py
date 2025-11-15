# Simple training scaffold for image classifier (binary: human vs ai)
# Usage (example): python models/train_image.py --data_dir ./data/images --epochs 5 --batch 16
import argparse
import os
from torchvision import datasets, transforms
import torch
from torch.utils.data import DataLoader
import timm
import torch.nn as nn
import torch.optim as optim

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', required=True)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--save', default='models/image_model.pth')
    return p.parse_args()

def main():
    args = get_args()
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    train_ds = datasets.ImageFolder(os.path.join(args.data_dir,'train'), transform=transform)
    val_ds = datasets.ImageFolder(os.path.join(args.data_dir,'val'), transform=transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)

    model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device); labels = labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        print(f"Epoch {epoch+1}/{args.epochs} train_loss={running/len(train_loader):.4f}")
    torch.save(model.state_dict(), args.save)
    print('Saved model to', args.save)

if __name__=='__main__':
    main()
