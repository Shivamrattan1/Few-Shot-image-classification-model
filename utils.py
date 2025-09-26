import warnings
import torch
from torchvision import transforms
from PIL import Image
from model import PrototypicalNetwork, load_backbone

def load_model(model_path, device):
    """Load the trained model."""
    backbone = load_backbone().to(device)
    model = PrototypicalNetwork(backbone).to(device)
    
    # Suppress the specific torch.load warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    
    model.eval()
    return model

def preprocess_image(image_path, device):
    """Preprocess an image for the model."""
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # Convert grayscale to RGB
    ])
    image = Image.open(image_path).convert("L")  # Convert to grayscale
    image = transform(image).unsqueeze(0).to(device)  # Add batch dimension
    return image

def create_prototype(model, images):
    """Create a class prototype from a list of images."""
    with torch.no_grad():
        features = [model.backbone(image) for image in images]
        features = torch.stack(features).mean(dim=0)  # Average features
    return features

def predict_class(model, test_image, class_prototypes):
    """Predict the class of a test image."""
    with torch.no_grad():
        test_feature = model.backbone(test_image)
        distances = {class_name: torch.norm(test_feature - prototype).item()
                    for class_name, prototype in class_prototypes.items()}
        predicted_class = min(distances, key=distances.get)
    return predicted_class