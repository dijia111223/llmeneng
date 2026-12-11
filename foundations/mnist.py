import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.optim as optim


## 1. 数据集
transform =transforms.ToTensor()

train_data = datasets.MNIST(root='data/mnist',train=True,download=True,transform=transform)
test_data = datasets.MNIST(root='data/mnist',train=False,download=True,transform=transform)

train_loader=DataLoader(train_data,batch_size=64,shuffle=True)
test_loader=DataLoader(test_data,batch_size=64,shuffle=False)

### 2. 模型
model =nn.Sequential(
    nn.Flatten(),
    nn.Linear(784,512),
    nn.ReLU(),
    nn.Linear(512,10),

)

# 3. 损失函数和优化器
criterion =nn.CrossEntropyLoss()
optimizer=optim.SGD(model.parameters(),lr=0.11)

#4. 训练循环
num_epochs=3
for epoch in range(num_epochs):
     running_loss=0.0
     for image,label in train_loader:
        optimizer.zero_grad()
        output=model(image)
        loss=criterion(output,label)
        loss.backward()
        optimizer.step()
        running_loss+=loss.item()
     print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss:.4f}")
#5. 测试循环
with torch.no_grad():
    total=0
    correct=0
    
    for image,label in test_loader:
           output=model(image)
           predicted=torch.argmax(output.data,dim=1)
           correct+=(predicted==label).sum().item()
           total+=label.size(0)
print(f"Accuracy: {100 * correct / total:.2f}%")