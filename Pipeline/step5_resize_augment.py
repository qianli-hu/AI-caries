#!/usr/bin/env python3
"""
EXECUTION ORDER: Step 6 (can run in parallel with Steps 3-5)

Photo Resizer and Augmenter for Caries Patient Images

This script:
1. Reads original photos from /data/training_data/AI_Caries_raw_data/<patient_folder>/
2. Resizes only "术前上颌.JPG", "术前下颌.JPG", "术前正中开口.JPG" 
3. Determines aspect ratio and resizes to 600x400 or 400x600 accordingly
4. Creates augmented versions (tilt and shift) for each resized photo
5. Saves to /data/training_data/resized_photos/600400_version0/
"""
import os
import sys
import cv2
import numpy as np
import random
from pathlib import Path
from PIL import Image
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PhotoResizerAugmenter:
    def __init__(self, source_dir: str = "/data/training_data/AI_Caries_raw_data", 
                 output_dir: str = "/data/training_data/resized_photos/600400_version0"):
        """
        Initialize the PhotoResizerAugmenter.
        
        Args:
            source_dir: Directory containing patient folders with original photos
            output_dir: Directory to save resized and augmented photos
        """
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        
        # Target photos to process
        self.target_photos = ["术前上颌.JPG", "术前下颌.JPG", "术前正中开口.JPG"]
        
        # Augmentation parameters
        self.shift_x = random.randint(0, 5)
        self.shift_y = random.randint(0, 5)
        self.tilt_angle = random.uniform(-5, 5)
        
        # Counters for final statistics
        self.count_600x400 = 0
        self.count_400x600 = 0
        
    def create_output_structure(self):
        """Create the output directory structure."""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created output directory: {self.output_dir}")
        except Exception as e:
            logger.error(f"Error creating output directory: {e}")
            return False
        return True
    
    def shift_image(self, image, shift_x, shift_y):
        """
        Shift an image by specified pixels and fill empty areas with black.
        
        Args:
            image: Input image
            shift_x: Horizontal shift in pixels
            shift_y: Vertical shift in pixels
        """
        h, w = image.shape[:2]
        
        # Create translation matrix
        translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        
        # Apply translation
        shifted = cv2.warpAffine(image, translation_matrix, (w, h), 
                                borderValue=(0, 0, 0))
        
        return shifted
    
    def tilt_image(self, image, angle):
        """
        Tilt an image by specified angle and fill empty areas with black.
        
        Args:
            image: Input image
            angle: Tilt angle in degrees (-5 to 5)
        """
        h, w = image.shape[:2]
        
        # Convert angle to radians
        angle_rad = np.radians(angle)
        
        # Create shear transformation matrix
        shear_matrix = np.float32([[1, np.tan(angle_rad), 0], [0, 1, 0]])
        
        # Apply shear transformation
        tilted = cv2.warpAffine(image, shear_matrix, (w, h), 
                               borderValue=(0, 0, 0))
        
        return tilted
    
    def find_target_photos(self, directory: Path) -> list:
        """
        Find only the target photos in a directory.
        
        Args:
            directory: Directory to search for target photos
            
        Returns:
            List of target photo file paths
        """
        target_files = []
        
        try:
            for target_photo in self.target_photos:
                photo_path = directory / target_photo
                if photo_path.exists():
                    target_files.append(photo_path)
                    logger.info(f"Found target photo: {target_photo}")
                else:
                    logger.warning(f"Target photo not found: {target_photo}")
        except Exception as e:
            logger.error(f"Error scanning directory {directory}: {e}")
            
        return target_files
    
    def determine_resize_dimensions(self, image_path: Path) -> tuple:
        """
        Determine resize dimensions based on image aspect ratio.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Tuple of (width, height) for resizing
        """
        try:
            with Image.open(image_path) as img:
                width, height = img.size
                
                # If width > height, resize to 600x400
                if width > height:
                    return (600, 400)
                else:
                    return (400, 600)
        except Exception as e:
            logger.error(f"Error reading image dimensions {image_path}: {e}")
            return (600, 400)  # Default fallback
    
    def process_single_photo(self, input_path: Path, patient_output_dir: Path) -> bool:
        """
        Process a single photo: resize and create augmented versions.
        
        Args:
            input_path: Path to input image
            patient_output_dir: Output directory for patient
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Read image with OpenCV for augmentation
            image = cv2.imread(str(input_path))
            if image is None:
                logger.error(f"Could not read image: {input_path}")
                return False
            
            # Determine resize dimensions
            target_size = self.determine_resize_dimensions(input_path)
            
            # Update counters
            if target_size == (600, 400):
                self.count_600x400 += 1
            else:
                self.count_400x600 += 1
            
            # Resize image
            resized = cv2.resize(image, target_size)
            
            # Create base filename
            base_name = input_path.stem
            
            # Save original resized image
            original_path = patient_output_dir / f"{base_name}.jpg"
            cv2.imwrite(str(original_path), resized)
            logger.info(f"Saved resized: {original_path}")
            
            # Create shifted version
            shifted = self.shift_image(resized, self.shift_x, self.shift_y)
            shift_path = patient_output_dir / f"{base_name}_shift_{self.shift_x}_{self.shift_y}.jpg"
            cv2.imwrite(str(shift_path), shifted)
            logger.info(f"Saved shifted: {shift_path}")
            
            # Create tilted version
            tilted = self.tilt_image(resized, self.tilt_angle)
            angle_suffix = f"{abs(self.tilt_angle):.1f}_{'pos' if self.tilt_angle >= 0 else 'neg'}"
            tilt_path = patient_output_dir / f"{base_name}_tilt_{angle_suffix}.jpg"
            cv2.imwrite(str(tilt_path), tilted)
            logger.info(f"Saved tilted: {tilt_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error processing {input_path}: {e}")
            return False
    
    def process_patient_photos(self, patient_dir: Path) -> int:
        """
        Process target photos for a single patient.
        
        Args:
            patient_dir: Path to patient directory
            
        Returns:
            Number of successfully processed images
        """
        logger.info(f"Processing patient: {patient_dir.name}")
        
        # Find only target photos in patient directory
        target_files = self.find_target_photos(patient_dir)
        
        if not target_files:
            logger.warning(f"No target photos found in {patient_dir}")
            return 0
        
        logger.info(f"Found {len(target_files)} target photos in {patient_dir.name}")
        
        # Create patient output directory
        patient_output_dir = self.output_dir / patient_dir.name
        patient_output_dir.mkdir(parents=True, exist_ok=True)
        
        successful = 0
        for img_path in target_files:
            if self.process_single_photo(img_path, patient_output_dir):
                successful += 1
        
        logger.info(f"Successfully processed {successful}/{len(target_files)} target photos for {patient_dir.name}")
        return successful
    
    def process_all_patients(self):
        """Process all patient directories."""
        logger.info("Starting photo resizing and augmentation process...")
        logger.info(f"Source directory: {self.source_dir}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Target photos: {self.target_photos}")
        logger.info(f"Augmentation parameters - Shift: ({self.shift_x}, {self.shift_y}), Tilt: {self.tilt_angle:.1f}°")
        
        # Create output structure
        if not self.create_output_structure():
            return
        
        # Check if source directory exists
        if not self.source_dir.exists():
            logger.error(f"Source directory {self.source_dir} does not exist!")
            return
        
        # Find all patient directories
        patient_dirs = [d for d in self.source_dir.iterdir() if d.is_dir()]
        
        if not patient_dirs:
            logger.error("No patient directories found!")
            return
        
        logger.info(f"Found {len(patient_dirs)} patient directories")
        
        total_photos = 0
        total_successful = 0
        
        for patient_dir in patient_dirs:
            try:
                successful = self.process_patient_photos(patient_dir)
                total_successful += successful
                total_photos += len(self.find_target_photos(patient_dir))
            except Exception as e:
                logger.error(f"Error processing patient {patient_dir}: {e}")
        
        logger.info(f"Processing complete!")
        logger.info(f"Successfully processed {total_successful}/{total_photos} target photos")
        logger.info(f"Resized and augmented photos saved to: {self.output_dir}")
        
        # Print final statistics
        logger.info("=" * 60)
        logger.info("FINAL STATISTICS:")
        logger.info(f"Photos resized to 600x400: {self.count_600x400}")
        logger.info(f"Photos resized to 400x600: {self.count_400x600}")
        logger.info(f"Total photos processed: {self.count_600x400 + self.count_400x600}")
        logger.info("=" * 60)

def main():
    """Main function to run the photo resizing and augmentation."""
    source_dir = "/data/training_data/AI_Caries_raw_data"
    output_dir = "/data/training_data/resized_photos/600400_version0"
    
    # Validate source directory
    if not os.path.exists(source_dir):
        print(f"Error: Source directory '{source_dir}' does not exist!")
        return
    
    if not os.path.isdir(source_dir):
        print(f"Error: '{source_dir}' is not a directory!")
        return
    
    print(f"Source directory: {source_dir}")
    print(f"Output directory: {output_dir}")
    print("Starting photo resizing and augmentation...")
    
    resizer = PhotoResizerAugmenter(source_dir, output_dir)
    resizer.process_all_patients()

if __name__ == "__main__":
    main()

