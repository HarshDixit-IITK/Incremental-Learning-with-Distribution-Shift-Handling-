import os
import torch
import torch.nn as nn
import numpy as np
from torchvision import models, transforms
from sklearn.metrics import accuracy_score

# Define ResNet-based feature extractor
class ResNetFeatureExtractor(nn.Module):
    def __init__(self):
        super(ResNetFeatureExtractor, self).__init__()
        self.resnet = models.resnet18(pretrained=True)
        self.resnet.fc = nn.Identity()  # Remove classification head

    def forward(self, x):
        return self.resnet(x)

# Preprocessing function for images
def preprocess_images(images):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return torch.stack([transform(img) for img in images])

# Load dataset from a .pth file
def load_pth_dataset(path):
    data = torch.load(path)
    return data['data'], data.get('targets', None)

# Extract features using ResNet with caching
def extract_features_with_cache(model, data_path, cache):
    if data_path in cache:
        print(f"Using cached features for {data_path}")
        return cache[data_path]
    
    images, labels = load_pth_dataset(data_path)
    images = preprocess_images(images).to(device)
    with torch.no_grad():
        features = model(images).cpu().numpy()
    cache[data_path] = (features, labels)
    return features, labels

# Train Linear Weighted Prediction (LwP)
def train_lwp(features, labels):
    X = torch.tensor(features, dtype=torch.float32)
    Y = torch.tensor(labels, dtype=torch.float32)
    weights = torch.linalg.pinv(X.T @ X) @ X.T @ Y
    return weights

# Predict labels using LwP
def predict_lwp(features, weights):
    X = torch.tensor(features, dtype=torch.float32)
    predictions = X @ weights
    return predictions.argmax(dim=1).numpy()

# Define paths
train_data_path = "mini_project2 dataset/part_one_dataset/train_data/"
eval_data_path = "mini_project2 dataset/part_one_dataset/eval_data/"

# Initialize ResNet model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet_model = ResNetFeatureExtractor().to(device)
resnet_model.eval()

# Cache for dataset features
feature_cache = {}

# Initialize variables
weights_cache = []
accuracy_matrix = np.zeros((10, 10))

# Cumulative training dataset
cumulative_features = []
cumulative_labels = []

# Sequential training of f1 to f10
for i in range(1, 11):
    train_path = os.path.join(train_data_path, f"{i}_train_data.tar.pth")
    features, labels = extract_features_with_cache(resnet_model, train_path, feature_cache)
    
    # Aggregate features and labels from previous datasets
    if i == 1:
        cumulative_features = features
        cumulative_labels = torch.nn.functional.one_hot(torch.tensor(labels), num_classes=10).numpy()
    else:
        predicted_labels = predict_lwp(features, weights)
        cumulative_features = np.vstack((cumulative_features, features))
        cumulative_labels = np.vstack((cumulative_labels, torch.nn.functional.one_hot(torch.tensor(predicted_labels), num_classes=10).numpy()))
    
    # Train f_i using cumulative dataset
    weights = train_lwp(cumulative_features, cumulative_labels)
    weights_cache.append(weights)
    print(f"Trained model f{i} with cumulative data from D1 to D{i}")

# Evaluate each model on held-out datasets
for i in range(1, 11):
    weights = weights_cache[i - 1]
    for j in range(1, i + 1):
        eval_path = os.path.join(eval_data_path, f"{j}_eval_data.tar.pth")
        eval_features, eval_labels = extract_features_with_cache(resnet_model, eval_path, feature_cache)
        predictions = predict_lwp(eval_features, weights)
        accuracy_matrix[i - 1, j - 1] = accuracy_score(eval_labels, predictions)
        print(f"Model f{i} predicted accuracy for Dataset {j}: {accuracy_matrix[i - 1, j - 1]:.4f}")

# Print the accuracy matrix
print("\nFinal Accuracy Matrix:")
print(accuracy_matrix)
