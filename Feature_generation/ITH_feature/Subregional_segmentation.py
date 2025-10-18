"""
Subregional Segmentation Module
This script segments tumor regions into subregions using SLIC superpixel algorithm for intratumoral heterogeneity analysis.
"""
import os
import numpy as np
import SimpleITK as sitk
import cv2
from tqdm import tqdm
import argparse


class SubregionalSegmentation:
    """
    A class for segmenting tumor regions into subregions using SLIC superpixel algorithm.
    This helps quantify intratumoral heterogeneity by dividing the tumor into distinct regions.
    """
    
    def __init__(self, region_size=8, ruler=20.0, iterations=20):
        """
        Initialize the subregional segmentation class with SLIC parameters.
        
        Args:
            region_size (int): Size of the regions in SLIC algorithm
            ruler (float): Balances color and space proximity
            iterations (int): Number of iterations for SLIC algorithm
        """
        self.region_size = region_size
        self.ruler = ruler
        self.iterations = iterations
    
    def process_single_image(self, image_path, output_mask_dir, output_image_dir):
        """
        Process a single image to generate subregional segmentations.
        
        Args:
            image_path (str): Path to input image
            output_mask_dir (str): Directory to save output masks
            output_image_dir (str): Directory to save output images
            
        Returns:
            int: Number of segments generated
        """
        # Ensure output directories exist
        os.makedirs(output_mask_dir, exist_ok=True)
        os.makedirs(output_image_dir, exist_ok=True)
        
        # Read image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        
        # Initialize SLIC object
        slic = cv2.ximgproc.createSuperpixelSLIC(img, region_size=self.region_size, ruler=self.ruler)
        
        # Run SLIC algorithm iterations
        slic.iterate(self.iterations)
        
        # Get superpixel label matrix
        label_slic = slic.getLabels() 
        
        segment_count = 0
        for (_, segVal) in enumerate(np.unique(label_slic)):
            # Create superpixel mask
            mask = np.where(label_slic == segVal, 255, 0).astype("uint8")
            
            # Get pixels in the current superpixel
            superpixel_pixels = img[mask > 0]

            # Calculate average grayscale of the superpixel
            avg_color = np.mean(superpixel_pixels)

            # Check if color is not black
            if not np.all(avg_color == 0):
                
                # Apply superpixel mask to original image
                applied_img = cv2.bitwise_and(img, img, mask=mask)

                # Create mask for the shadow part in the superpixel
                _, eff_mask = cv2.threshold(applied_img, 0, 1, cv2.THRESH_BINARY)
                
                # Connected component analysis
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(eff_mask, connectivity=8)

                # Find the region with the maximum number of pixels
                largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) if num_labels > 1 else 0
            
                # Check if the maximum region has more than 9 pixels and is larger than (3,3)
                if largest_label > 0 and stats[largest_label, cv2.CC_STAT_WIDTH] > 3 and \
                   stats[largest_label, cv2.CC_STAT_HEIGHT] > 3 and stats[largest_label, cv2.CC_STAT_AREA] > 9:

                    segment_count += 1  # Counter
                    
                    # Create mask, keeping only the largest region
                    eff_mask = np.where(labels == largest_label, 1, 0).astype(np.uint8)
                    
                    # Create file paths
                    filename = os.path.basename(image_path)
                    file_name, _ = os.path.splitext(filename)
                    
                    # Complete save paths
                    mask_path = os.path.join(output_mask_dir, "{}_segment{}.nii.gz".format(file_name, segment_count))
                    applied_img_path = os.path.join(output_image_dir, "{}_segment{}.nii.gz".format(file_name, segment_count))
                    
                    # Save binary mask in NIfTI format using SimpleITK
                    sitk.WriteImage(sitk.GetImageFromArray(eff_mask), mask_path)

                    # Save image with applied mask
                    sitk.WriteImage(sitk.GetImageFromArray(applied_img), applied_img_path)
        
        return segment_count
    
    def process_directory(self, input_dir, output_mask_dir, output_image_dir):
        """
        Process all images in a directory to generate subregional segmentations.
        
        Args:
            input_dir (str): Directory containing input images
            output_mask_dir (str): Directory to save output masks
            output_image_dir (str): Directory to save output images
            
        Returns:
            dict: Summary of processing results
        """
        # Check if input directory exists
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        # Get all image files
        image_files = [f for f in os.listdir(input_dir)]
        
        if not image_files:
            print(f"No files found in {input_dir}")
            return {"processed": 0, "total_segments": 0}
        
        print(f"Found {len(image_files)} files to process")
        
        # Initialize counters
        total_segments = 0
        
        # Process all files in the original image folder
        for filename in tqdm(image_files, desc="Processing images"):
            # Construct complete file path
            file_path = os.path.join(input_dir, filename)
            
            try:
                # Process single image
                segment_count = self.process_single_image(file_path, output_mask_dir, output_image_dir)
                total_segments += segment_count
            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")
        
        # Return summary
        summary = {
            "processed": len(image_files),
            "total_segments": total_segments
        }
        
        print(f"Processing complete. Total segments generated: {total_segments}")
        return summary


def parse_arguments():
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(description='Segment tumor regions into subregions using SLIC superpixel algorithm')
    parser.add_argument('--input_dir', type=str, default="PATH_TO_IMAGE_DIRECTORY", 
                        help='Directory containing input images (e.g., ./png)')
    parser.add_argument('--output_mask_dir', type=str, default="PATH_TO_MASK_OUTPUT_DIRECTORY", 
                        help='Directory to save output masks (e.g., ./mask)')
    parser.add_argument('--output_image_dir', type=str, default="PATH_TO_IMAGE_OUTPUT_DIRECTORY", 
                        help='Directory to save output images (e.g., ./image)')
    parser.add_argument('--region_size', type=int, default=8, 
                        help='Size of the regions in SLIC algorithm')
    parser.add_argument('--ruler', type=float, default=20.0, 
                        help='Balances color and space proximity in SLIC')
    parser.add_argument('--iterations', type=int, default=20, 
                        help='Number of iterations for SLIC algorithm')
    
    return parser.parse_args()


def main():
    """
    Main function to run the subregional segmentation.
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Replace placeholder paths with actual paths if needed
    input_dir = args.input_dir
    output_mask_dir = args.output_mask_dir
    output_image_dir = args.output_image_dir
    
    # If using default placeholder paths, prompt user
    if input_dir == "PATH_TO_IMAGE_DIRECTORY" or output_mask_dir == "PATH_TO_MASK_OUTPUT_DIRECTORY" or \
       output_image_dir == "PATH_TO_IMAGE_OUTPUT_DIRECTORY":
        print("Please update the default paths in the code or provide them as command line arguments.")
        print("Example usage:")
        print("python Subregional_segmentation_en.py --input_dir ./png --output_mask_dir ./mask --output_image_dir ./image")
        return
    
    # Initialize segmenter
    segmenter = SubregionalSegmentation(
        region_size=args.region_size,
        ruler=args.ruler,
        iterations=args.iterations
    )
    
    # Process directory
    segmenter.process_directory(input_dir, output_mask_dir, output_image_dir)


if __name__ == "__main__":
    main()