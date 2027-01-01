from pathlib import Path
import torch 
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50, ResNet50_Weights
from torchvision import transforms

torch.manual_seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 

#loading data from online training, validation and test images

BASE_DIR = Path(__file__).resolve().parent

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  #(3, 224, 224) shape due to 3 channels (rgb)
])

train_dataset = ImageFolder(BASE_DIR / 'train', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True) #(32,3,224,224) shape

train_dataset = ImageFolder(BASE_DIR / 'test', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True) #(32,3,224,224) shape

train_dataset = ImageFolder(BASE_DIR / 'valid', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True) #(32,3,224,224) shape

model = resnet50(weights=ResNet50_Weights.DEFAULT) #using pretrained weights on resnet backbone


