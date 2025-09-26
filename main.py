# Omniglot contains grayscale characters from different scripts.
# The model learns general feature extraction techniques (such as strokes, edges, shapes).
# It learns how to compare and differentiate classes rather than memorizing specific ones.

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Omniglot
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm
import numpy as np
import random
from torch.cuda.amp import GradScaler, autocast

# Set device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Hyperparameters
EPOCHS = 30
LEARNING_RATE = 0.001
N_WAY = 10   # Number of classes per episode
K_SHOT = 10   # Number of samples per class in the support set
QUERY_SIZE = 10  # Number of samples per   class in the query set

# Custom function to convert grayscale to 3-channel
def grayscale_to_rgb(x):
    return x.repeat(3, 1, 1)   #(C,H,W)

# Data preprocessing
transform = transforms.Compose([
    transforms.Resize((28, 28)),  # Resize images to 28x28
    transforms.ToTensor(),  # Convert images to PyTorch tensors  [normalizes pixel values to [0-1] from [0-255]] 
    # Tensor format is (C,H,W) as resnet expects channel first but pil image(python image library store it as (H,W,C))
    transforms.Lambda(grayscale_to_rgb),  # Convert grayscale to 3-channel
])

# Load Omniglot dataset
train_dataset = Omniglot(root="./data", background=True, transform=transform, download=True)
test_dataset = Omniglot(root="./data", background=False, transform=transform, download=True) 
# Uses background=True (contains 30 alphabets) (~964 character classes), used for training
# Uses background=False (contains 20 different alphabets) (~659 character classes),  used for testing

# Custom sampler for episodic learning
class EpisodicSampler(Dataset):
    def __init__(self, dataset, n_way, k_shot, query_size):
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.query_size = query_size
        self.data = self._group_by_class()

    def _group_by_class(self):
        """Groups data by class."""
        class_dict = {}
        for idx in range(len(self.dataset)):
            _, label = self.dataset[idx]
            if label not in class_dict:
                class_dict[label] = []
            class_dict[label].append(idx)
        return class_dict   # keys=class labels     values=image indices
        # eg -     {[0:1,3,7,12], .....}     class 0 has images 1,3 and so on in it

    def __len__(self):
        return len(self.data)   # Returns no. of unique classes in the dataset 

    def __getitem__(self, _):
        """Samples an episode with N_WAY classes."""
        sampled_classes = random.sample(list(self.data.keys()), self.n_way)     # Randomly selects N-way classes for the episode from unique classes
        support_images, query_images = [], []      # empty lists for support set and query set
        support_labels, query_labels = [], []      

        for i, cls in enumerate(sampled_classes):
            indices = random.sample(self.data[cls], self.k_shot + self.query_size)
            # Randomly selects k_shot + query_size images from the sampled class.
            support_indices = indices[:self.k_shot]   # support_indices: First k_shot images.
            query_indices = indices[self.k_shot:]     # query_indices: Remaining query_size images

            support_images.extend([self.dataset[i][0] for i in support_indices]) 
            # [0] means extracts only image and ignores the label as dataset[i] returns the tuple containing both the image and the label
            query_images.extend([self.dataset[i][0] for i in query_indices])

            support_labels.extend([i] * self.k_shot)  
            # stores values like [0,0,0,1,1,1] for say k_shot=3 for no. of classes=2
            query_labels.extend([i] * self.query_size)

        support_images = torch.stack(support_images)
        # Converts the list of images into a single tensor with shape (N_WAY * K_SHOT, C, H, W).
        query_images = torch.stack(query_images)
        # Converts query images into a tensor with shape (N_WAY * QUERY_SIZE, C, H, W).
        support_labels = torch.tensor(support_labels, dtype=torch.long)
        # Converts label list into a tensor.
        query_labels = torch.tensor(query_labels, dtype=torch.long)
        # Converts label list into a tensor.

        return support_images, query_images, support_labels, query_labels

# Create data loaders
train_loader = DataLoader(
    EpisodicSampler(train_dataset, N_WAY, K_SHOT, QUERY_SIZE),
    batch_size=1,
    shuffle=True,
    num_workers=0,  # Set to 0 for Windows compatibility, 0 means all data loading runs on the main process
    pin_memory=True    # Optimizes data transfer between CPU and GPU. If using a GPU, enabling pin_memory=True speeds up loading.
)
test_loader = DataLoader(
    EpisodicSampler(test_dataset, N_WAY, K_SHOT, QUERY_SIZE),
    batch_size=1,
    shuffle=False,
    num_workers=0,  # Set to 0 for Windows compatibility
    pin_memory=True
)

# Load pre-trained ResNet-18
weights = ResNet18_Weights.IMAGENET1K_V1  # Loads the ResNet-18 model pre-trained on ImageNet 
backbone = resnet18(weights=weights)    #  initializes ResNet-18 with these pre-trained weights.
backbone.fc = nn.Identity()  # Remove the final fully connected layer because we don't need direct class predictions, we need feature embeddings
# nn.Identity() is a placeholder that does nothing — it simply passes the output as-is.
backbone = backbone.to(device)   # moves model to gpu if available 

# Prototypical Network
class PrototypicalNetwork(nn.Module):
    def __init__(self, backbone):
        super(PrototypicalNetwork, self).__init__()
        self.backbone = backbone # backbone is ResNet-18 without the FC layer, which extracts feature embeddings.
        # The model doesn’t have a classification head—it just computes similarity.

    def forward(self, support, query):
        support_features = self.backbone(support)  # (N_WAY * K_SHOT, feature_dim)
        query_features = self.backbone(query)  # (N_WAY * QUERY_SIZE, feature_dim)
        # Extracts feature embeddings for support and query images.

        # Compute class prototypes (mean of support features per class)
        support_features = support_features.view(N_WAY, K_SHOT, -1) # Reshapes support_features so each class has K_SHOT feature vectors.
        prototypes = support_features.mean(dim=1)  # (N_WAY, feature_dim), computes class prototype 
        # eg //
        # support_features.shape = (3, 2, feature_dim)  # 3 classes, 2 examples per class
        # prototypes.shape = (3, feature_dim)  # Mean of 2 examples per class
        # //
        
        # Compute distances between query features and prototypes
        distances = torch.cdist(query_features, prototypes)  # (N_WAY * QUERY_SIZE, N_WAY)
        # Each query sample gets a distance score for each of the N_WAY classes.
        # Computes Euclidean distance between query features and class prototypes
        logits = -distances  # Convert distances to similarity scores
        # Lower distance → More similar to that class
        return logits

# Initialize model, loss function, and optimizer
model = PrototypicalNetwork(backbone).to(device)  
criterion = nn.CrossEntropyLoss() # CrossEntropyLoss is the standard loss function for classification tasks.
# It compares the model's predicted class probabilities (logits) to the true class labels.
# CrossEntropyLoss converts logits into probabilities (softmax internally) and computes the loss.
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) # Uses Adam optimizer, which adapts learning rates for each parameter.
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)  # Learning rate scheduler
# Reduces the learning rate every step_size epochs (default: 10).
# gamma=0.1 → Multiplies the learning rate by 0.1 every 10 epochs.
# Large steps at the start → Faster convergence.
# Smaller steps later → Fine-tuning for better accuracy.
scaler = torch.amp.GradScaler() # Uses automatic mixed precision (AMP) to speed up training. (optional)
# Computes some operations in float16 instead of float32 to save memory and improve speed.


# Training function
def train(model, train_loader, optimizer, criterion, scaler):
    # model → The Prototypical Network (ResNet-based feature extractor + prototype classifier).
    # train_loader → Provides episodes (batches of support & query images).
    # optimizer → Adam optimizer to update model weights.
    # criterion → CrossEntropyLoss function to compute classification error.
    # scaler → For mixed precision training (improves speed & reduces memory usage).

    model.train()
    total_loss, total_accuracy = 0, 0 # track performance over multiple episodes.

    for support_images, query_images, support_labels, query_labels in tqdm(train_loader, desc="Training"): # Loops over the train_loader
        support_images, query_images, query_labels = (
            support_images.squeeze(0).to(device), 
            query_images.squeeze(0).to(device), 
            query_labels.squeeze(0).to(device)
            # Since batch_size=1, the tensors have an extra first dimension, squeeze(0) removes this extra dimension
        )

        optimizer.zero_grad() # Before computing new gradients, we clear old gradients from the previous iteration.

        with torch.amp.autocast(device_type="cuda"):   # Runs some operations in float16 (half precision) to improve speed.
            logits = model(support_images, query_images) #  Computes logits (negative distances between query images & prototypes).
            loss = criterion(logits, query_labels) # Applies CrossEntropyLoss to measure classification error.

        scaler.scale(loss).backward() # Scales gradients before backpropagation to prevent underflow in float16.
        # loss.backward() computes gradients of the loss w.r.t. model parameters (weights & biases).
        scaler.step(optimizer) #  Updates model weights.
        scaler.update() # Adjusts scaling factor dynamically to maintain training stability.

        predictions = torch.argmax(logits, dim=1) # Finds the predicted class.
        accuracy = (predictions == query_labels).float().mean() # (predictions == query_labels) → Checks how many predictions match the ground truth
        # float().mean() → Computes average accuracy over all query images.
        total_loss += loss.item()
        total_accuracy += accuracy.item()

    avg_loss = total_loss / len(train_loader) # len(train_loader) → Total number of episodes.
    avg_accuracy = total_accuracy / len(train_loader) # Computes average loss & accuracy per epoch.
    return avg_loss, avg_accuracy

# Testing function
def test(model, test_loader, criterion):
    model.eval() #  Disables dropout & batch normalization updates, making predictions stable.
    total_loss, total_accuracy = 0, 0

    with torch.no_grad(): # Disable Gradient Computation
        for support_images, query_images, support_labels, query_labels in tqdm(test_loader, desc="Testing"):
            support_images, query_images, query_labels = (
                support_images.squeeze(0).to(device), 
                query_images.squeeze(0).to(device), 
                query_labels.squeeze(0).to(device)
            )

            logits = model(support_images, query_images) # The Prototypical Network computes similarity scores between query images & prototypes.
            loss = criterion(logits, query_labels)

            predictions = torch.argmax(logits, dim=1)
            accuracy = (predictions == query_labels).float().mean()

            total_loss += loss.item()
            total_accuracy += accuracy.item()

    avg_loss = total_loss / len(test_loader)
    avg_accuracy = total_accuracy / len(test_loader)
    return avg_loss, avg_accuracy

# Training loop
best_accuracy = 0
for epoch in range(EPOCHS): # Each epoch means the model sees the entire training set once.
    train_loss, train_accuracy = train(model, train_loader, optimizer, criterion, scaler)
    test_loss, test_accuracy = test(model, test_loader, criterion)

    scheduler.step()  # Update learning rate

    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
    print("-" * 50)

    # Save the best model
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        torch.save(model.state_dict(), "best_model.pth")
        print(f"Saved new best model with accuracy: {best_accuracy:.4f}")

print(f"Best Test Accuracy: {best_accuracy:.4f}")