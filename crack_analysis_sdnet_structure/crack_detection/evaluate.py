import torch
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from torch.utils.data import DataLoader

from crack_detection.dataset import SDNETDataset
from crack_detection.model import CrackClassifier

dataset = SDNETDataset("data/sdnet")

loader = DataLoader(dataset,batch_size=32)

model = CrackClassifier()
model.load_state_dict(torch.load("sdnet_crack_model.pth",map_location="cpu"))

model.eval()

y_true=[]
y_pred=[]

for images,labels in loader:

    outputs = model(images)

    preds = torch.argmax(outputs,1)

    y_true.extend(labels.numpy())
    y_pred.extend(preds.numpy())

print("Accuracy:",accuracy_score(y_true,y_pred))
print("Precision:",precision_score(y_true,y_pred))
print("Recall:",recall_score(y_true,y_pred))
print("F1 Score:",f1_score(y_true,y_pred))