#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install torchvision')


# In[8]:


import torch
import torch.nn as nn
import torch.optim as optim  
from torch.utils.data import Dataset, DataLoader

print("PyTorch 环境准备就绪")

class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        return len(self.x)

images = torch.randn(100, 3, 32, 32)
labels = torch.randint(0, 10, (100,))

dataset = MyDataset(images, labels)
dataloader = DataLoader(dataset, batch_size=5, shuffle=False)

class MyAlexNet(nn.Module):
    def __init__(self):
        super(MyAlexNet, self).__init__()

        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):

        return self.features(x)

model = MyAlexNet()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

print("--- 开始训练演示 ---")

for epoch in range(3):
    total_loss = 0
    for batch_x, batch_y in dataloader:
        output = model(batch_x)  
        loss = criterion(output, batch_y)       
        optimizer.zero_grad()      
        loss.backward()   
        optimizer.step()      
        total_loss += loss.item()    
    print(f"训练周期 (Epoch) {epoch+1}, 平均误差 (Loss): {total_loss/20:.4f}")
print("--- 训练完成!") 


# In[ ]:




