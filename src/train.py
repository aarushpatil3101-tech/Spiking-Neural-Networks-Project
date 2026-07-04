import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from preprocess import load_and_preprocess
from spike_encoding import encode_to_spikes
from snn_model import PredictiveMaintenanceSNN

X_train, X_test, y_train, y_test = load_and_preprocess('../data/raw/sensor_data.csv')
spike_train = encode_to_spikes(X_train)
y_train = torch.tensor(y_train.values, dtype=torch.long)

dataset = TensorDataset(spike_train.permute(1,0,2), y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = PredictiveMaintenanceSNN(X_train.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(20):
    total_loss = 0
    for spikes, labels in loader:
        spikes = spikes.permute(1,0,2)
        optimizer.zero_grad()
        output = model(spikes).sum(dim=0)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f'Epoch {epoch+1}/20 Loss: {total_loss:.4f}')

torch.save(model.state_dict(), '../models/best_model.pth')
print('Model Saved')
