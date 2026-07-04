import torch
import torch.nn.functional as F

from spike_encoding import encode_to_spikes
from snn_model import PredictiveMaintenanceSNN


def identify_faulty_sensors(microphone, vibration, temp):

    faulty = []

    # Adjust these thresholds based on your machine
    if temp > 48:
        faulty.append("Temperature")

    if vibration > 0.5:
        faulty.append("Vibration")

    if microphone > 0.6:
        faulty.append("Microphone")

    return faulty


def predict(sample):

    # Convert sensor readings to spikes
    spike_sample = encode_to_spikes([sample])

    # Create model
    model = PredictiveMaintenanceSNN(len(sample))

    # Load trained weights
    model.load_state_dict(
        torch.load("../models/best_model.pth")
    )

    model.eval()

    with torch.no_grad():

        # Forward pass
        output = model(spike_sample)

        # Sum spikes over all timesteps
        output = output.sum(dim=0)

        # Convert outputs to probabilities
        probabilities = F.softmax(output, dim=1)

        healthy_prob = probabilities[0][0].item() * 100
        failure_prob = probabilities[0][1].item() * 100

        prediction = torch.argmax(
            output,
            dim=1
        ).item()

    # Identify suspicious sensors
    faulty_sensors = identify_faulty_sensors(
        sample[2],  # Temperature
        sample[1],  # Vibration
        sample[0]   # Microphone
    )

    return (
        prediction,
        healthy_prob,
        failure_prob,
        faulty_sensors
    )