from predict import predict

result = predict([0.3, 0.25, 35])

prediction = result[0]
healthy_prob = result[1]
failure_prob = result[2]
faulty_sensors = result[3]

print(f"Healthy Probability : {healthy_prob:.2f}%")
print(f"Failure Probability : {failure_prob:.2f}%")

if prediction == 0:
    print("Machine Healthy")
else:
    print("Failure Predicted")

if faulty_sensors:
    print("\nPossible Faulty Sensors:")
    for sensor in faulty_sensors:
        print("-", sensor)
else:
    print("\nNo sensor exceeds the threshold.")