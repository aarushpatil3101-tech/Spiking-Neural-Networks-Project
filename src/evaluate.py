import torch
from sklearn.metrics import accuracy_score
from preprocess import load_and_preprocess
from spike_encoding import encode_to_spikes
from snn_model import PredictiveMaintenanceSNN

X_train, X_test, y_train, y_test = load_and_preprocess('../data/raw/sensor_data.csv')
spike_test = encode_to_spikes(X_test)
model = PredictiveMaintenanceSNN(X_test.shape[1])
model.load_state_dict(torch.load('../models/best_model.pth'))
model.eval()

predictions = []
with torch.no_grad():
    for i in range(len(X_test)):
        sample = spike_test[:, i:i+1, :]
        output = model(sample).sum(dim=0)
        predictions.append(torch.argmax(output, dim=1).item())

print('Accuracy:', accuracy_score(y_test, predictions))
