# -*- coding: utf-8 -*-
"""
Deep Learning Feature Extraction Module
This script extracts features from images using a pre-trained ResNet18 model.   
"""
import torch
from torchvision.models import resnet18
import torchvision.transforms as transforms
from PIL import Image
import os
import csv


class DeepLearningFeatureExtractor:
    """
    A class for extracting deep learning features from images using pre-trained ResNet18 model.
    """
    
    def __init__(self):
        """
        Initialize the feature extractor with pre-trained ResNet18 model.
        """
        # Load pre-trained ResNet18 model
        self.model = resnet18(pretrained=True)  
        self.model.eval()  # Set model to evaluation mode
        
        # Define image preprocessing pipeline
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def extract_single_feature(self, image_path):
        """
        Extract features from a single image.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Extracted feature vector
        """
        try:
            img = Image.open(image_path)
            img_tensor = self.transform(img)
            img_tensor = img_tensor.unsqueeze(0).float()
            
            with torch.no_grad():
                feature = self.model(img_tensor)
                
            return feature[0].cpu().numpy()
        except Exception as e:
            print(f"Error extracting features from {image_path}: {str(e)}")
            return None
    
    def extract_features_from_folder(self, image_folder, supported_formats=('.jpg', '.png', '.jpeg')):
        """
        Extract features from all images in a folder.
        
        Args:
            image_folder (str): Path to the folder containing images
            supported_formats (tuple): Supported image file extensions
            
        Returns:
            tuple: (image_names, features_list)
        """
        all_features = []
        image_names = []
        
        if not os.path.exists(image_folder):
            print(f"Error: Folder {image_folder} does not exist")
            return image_names, all_features
        
        # Iterate through image files in the folder
        for filename in os.listdir(image_folder):
            if filename.lower().endswith(supported_formats):
                image_path = os.path.join(image_folder, filename)
                feature = self.extract_single_feature(image_path)
                
                if feature is not None:
                    image_names.append(filename)
                    all_features.append(feature)
        
        print(f"Successfully extracted features from {len(all_features)} images")
        return image_names, all_features
    
    def save_features_to_csv(self, features_list, csv_path, image_names=None):
        """
        Save extracted features to a CSV file.
        
        Args:
            features_list (list): List of feature vectors
            csv_path (str): Path to save the CSV file
            image_names (list, optional): List of image names corresponding to features
        """
        if not features_list:
            print("No features to save")
            return False
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        
        # Convert features to CSV-friendly format
        features_for_csv = [list(feature) for feature in features_list]
        
        with open(csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            
            # Write header
            headers = [f'feature_{i}' for i in range(len(features_for_csv[0]))]
            if image_names:
                headers.insert(0, 'image_name')
            writer.writerow(headers)
            
            # Write feature data
            for i, features in enumerate(features_for_csv):
                row = features.copy()
                if image_names:
                    row.insert(0, image_names[i])
                writer.writerow(row)
        
        print(f"Features successfully saved to {csv_path}")
        return True


def main():
    """
    Main function to extract features from images and save to CSV.
    """
    # TODO: Replace these paths with your actual paths
    image_folder = "PATH_TO_YOUR_IMAGE_FOLDER"  # e.g., "../data/images"
    output_csv = "PATH_TO_OUTPUT_CSV"  # e.g., "../results/extracted_features.csv"
    
    # Initialize feature extractor
    extractor = DeepLearningFeatureExtractor()
    
    # Extract features from folder
    image_names, features = extractor.extract_features_from_folder(image_folder)
    
    # Save features to CSV
    if features:
        extractor.save_features_to_csv(features, output_csv, image_names)


if __name__ == "__main__":
    main()