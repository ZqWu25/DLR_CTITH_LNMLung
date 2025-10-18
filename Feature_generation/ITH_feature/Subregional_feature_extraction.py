"""
Subregional Feature Extraction Module
This script extracts radiomics features from tumor subregions.
"""
import os
import pandas as pd
from radiomics import featureextractor
from tqdm import tqdm

def main():
    """
    Main function to extract radiomics features from images and labels.
    """
    # TODO: Replace these paths with your actual paths
    images_dir = "PATH_TO_IMAGE_DIRECTORY"  # e.g., "./image"
    labels_dir = "PATH_TO_LABEL_DIRECTORY"  # e.g., "./mask"
    output_file = "PATH_TO_OUTPUT_CSV"  # e.g., "./results/segfeatures.csv"
    
    # Check if default placeholder paths are used
    if images_dir == "PATH_TO_IMAGE_DIRECTORY" or labels_dir == "PATH_TO_LABEL_DIRECTORY" or output_file == "PATH_TO_OUTPUT_CSV":
        print("Please update the default paths in the code before running.")
        print("Example:")
        print("images_dir = './your_image_directory'")
        print("labels_dir = './your_label_directory'")
        print("output_file = './your_output_file.csv'")
        return
    
    # Initialize feature extraction settings
    settings = {}
    settings['binWidth'] = 2  # Set histogram bin width
    settings['sigma'] = [3, 5]  # Set Gaussian smoothing scales
    
    # Create feature extractor
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    
    # Disable all features first and enable specific ones
    extractor.disableAllFeatures()
    
    # Enable specific feature classes
    for feature_class in ['firstorder', 'shape2D', 'glszm', 'glrlm', 'gldm', 'ngtdm']:
        extractor.enableFeatureClassByName(feature_class)
    
    # Enable specific GLCM features
    glcm_features = [
        'Autocorrelation', 'JointAverage', 'ClusterProminence', 'ClusterShade',
        'ClusterTendency', 'Contrast', 'Correlation', 'DifferenceAverage',
        'DifferenceEntropy', 'DifferenceVariance', 'JointEnergy', 'JointEntropy',
        'Imc1', 'Imc2', 'Idm', 'MCC', 'Idmn', 'Id', 'Idn', 'InverseVariance',
        'MaximumProbability', 'SumEntropy', 'SumSquares'
    ]
    extractor.enabledFeatures['glcm'] = glcm_features
    
    # Get all image and label filenames
    image_files = [f for f in os.listdir(images_dir) if f.endswith('.nii.gz')]
    
    # Check if any image files were found
    if not image_files:
        print(f"No image files found in {images_dir}")
        return
    
    print(f"Found {len(image_files)} image files to process")
    
    # Initialize an empty DataFrame to store features
    all_features = pd.DataFrame()
    
    # Iterate through all image files
    for img_file in tqdm(image_files, desc="Processing images"):
        # Construct complete file paths
        image_path = os.path.join(images_dir, img_file)
        label_path = os.path.join(labels_dir, img_file)

        # Check if corresponding label file exists
        if not os.path.isfile(label_path):
            print(f"Warning: Label file for {img_file} not found in {labels_dir}")
            continue

        # Extract features with error handling
        try:
            # Extract features
            features = extractor.execute(image_path, label_path)
            
            # Add features to DataFrame
            features_df = pd.DataFrame([features.values()], 
                                     columns=features.keys(), 
                                     index=[img_file.split('.')[0].split('.')[0]])
            all_features = pd.concat([all_features, features_df])
            
        except Exception as e:
            print(f"Error processing {img_file}: {str(e)}")
            continue
    
    # Save features to CSV file if any were extracted
    if not all_features.empty:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
        
        # Save to CSV
        all_features.to_csv(output_file)
        print(f"Features successfully saved to {output_file}")
    else:
        print("No features were extracted successfully")


if __name__ == "__main__":
    main()