"""
Radiomics Feature Extraction Module
This script extracts radiomics features from medical images using pyradiomics library.
"""
import os
import pandas as pd
from radiomics import featureextractor as FEE
from progress.bar import Bar


class RadiomicsFeatureExtractor:
    """
    A class for extracting radiomics features from medical images using pyradiomics.
    """
    
    def __init__(self, params=None):
        """
        Initialize the radiomics feature extractor with specified parameters.
        
        Args:
            params (dict, optional): Parameters for the feature extractor
        """
        # Default parameters if none provided
        if params is None:
            self.params = {'sigma': [1.0, 3.0], "preCrop": True, 'binwidth': 25}
        else:
            self.params = params
        
        # Initialize feature extractor
        self.extractor = FEE.RadiomicsFeatureExtractor(**self.params)
    
    def extract_single_feature(self, image_path, label_path):
        """
        Extract radiomics features from a single image-mask pair.
        
        Args:
            image_path (str): Path to the image file
            label_path (str): Path to the mask file
            
        Returns:
            dict or None: Extracted features dictionary or None if extraction fails
        """
        try:
            # Extract features
            features = self.extractor.execute(image_path, label_path)
            return features
            
        except Exception:
            # Simplified error handling
            return None
    
    def extract_features_from_directories(self, images_dir, labels_dir, file_extension='.nii.gz'):
        """
        Extract radiomics features from all image-mask pairs in specified directories.
        
        Args:
            images_dir (str): Directory containing image files
            labels_dir (str): Directory containing mask files
            file_extension (str): File extension to filter (default: '.nii.gz')
            
        Returns:
            pd.DataFrame: DataFrame containing extracted features
        """
        # Get all image files with specified extension
        try:
            image_files = [f for f in os.listdir(images_dir) if f.endswith(file_extension)]
        except Exception:
            return pd.DataFrame()
        
        if not image_files:
            return pd.DataFrame()
        
        # Initialize DataFrame to store features
        all_features = pd.DataFrame()
        
        # Process files with progress bar
        with Bar('Processing images', max=len(image_files)) as bar:
            for img_file in image_files:
                # Construct file paths
                image_path = os.path.join(images_dir, img_file)
                label_path = os.path.join(labels_dir, img_file)  # Assuming same filename for mask
                
                # Extract features
                features = self.extract_single_feature(image_path, label_path)
                
                if features:
                    # Create DataFrame from features and add to results
                    # Create a meaningful index name by removing extensions
                    index_name = os.path.splitext(os.path.splitext(img_file)[0])[0]
                    features_df = pd.DataFrame([features.values()], columns=features.keys(), index=[index_name])
                    all_features = pd.concat([all_features, features_df])
                
                bar.next()
        
        # Removed success message
        return all_features
    
    def save_features_to_csv(self, features_df, output_path):
        """
        Save extracted features to a CSV file.
        
        Args:
            features_df (pd.DataFrame): DataFrame containing features
            output_path (str): Path to save the CSV file
            
        Returns:
            bool: True if successful, False otherwise
        """
        if features_df.empty:
            return False
        
        try:
            # Ensure output directory exists
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            
            # Save to CSV
            features_df.to_csv(output_path)
            return True
        except Exception:
            return False


def main():
    """
    Main function to extract radiomics features and save to CSV.
    """
    # TODO: Replace these paths with your actual paths
    images_dir = "PATH_TO_YOUR_IMAGES_DIRECTORY"  # e.g., "../data/images"
    labels_dir = "PATH_TO_YOUR_LABELS_DIRECTORY"  # e.g., "../data/masks"
    output_csv = "PATH_TO_OUTPUT_CSV"  # e.g., "../results/radiomics_features.csv"
    file_extension = ".nii.gz"  # Adjust based on your file format (.nrrd, .nii.gz, etc.)
    
    # Optional: Custom parameters for feature extraction
    custom_params = {
        'sigma': [1.0, 3.0],
        "preCrop": True,
        'binwidth': 25
    }
    
    # Initialize extractor
    extractor = RadiomicsFeatureExtractor(custom_params)
    
    # Extract features
    features_df = extractor.extract_features_from_directories(images_dir, labels_dir, file_extension)
    
    # Save features to CSV
    if not features_df.empty:
        extractor.save_features_to_csv(features_df, output_csv)


if __name__ == "__main__":
    main()