import torch 
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

torch.manual_seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 

model = resnet50(weights=ResNet50_Weights.DEFAULT) #using pretrained weights on resnet backbone
