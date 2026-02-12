import fiftyone.zoo as foz
import fiftyone as fo
import os
import json

def extract_data():
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="train",
        label_types=["detections", "segmentations"],
        # classes=["person", "car", "truck", "traffic light"],
        max_samples=500,
        shuffle=True,
        seed=42,
        dataset_dir=os.getcwd()
    )
    
    # Load COCO annotations to get captions
    annotations_path = os.path.join(os.getcwd(), "coco-2017/train/labels.json")
    captions_path = os.path.join(os.getcwd(), "coco-2017/raw/annotations/captions_train2017.json")
    
    # Load captions from COCO annotations
    image_captions = {}
    if os.path.exists(captions_path):
        with open(captions_path, 'r') as f:
            coco_captions = json.load(f)
            
        # Map image_id to captions
        for ann in coco_captions['annotations']:
            img_id = ann['image_id']
            if img_id not in image_captions:
                image_captions[img_id] = []
            image_captions[img_id].append(ann['caption'])
    
    # Load main annotations to map filenames to image IDs
    image_id_mapping = {}
    if os.path.exists(annotations_path):
        with open(annotations_path, 'r') as f:
            coco_data = json.load(f)
        
        for img in coco_data['images']:
            image_id_mapping[img['file_name']] = img['id']
    
    # Create dictionary to store image-wise data
    image_data = {}
    
    for sample in dataset:
        sample_id = sample.id
        image_path = sample.filepath
        
        # Get COCO image ID from filename
        filename = os.path.basename(image_path)
        coco_image_id = image_id_mapping.get(filename)
        
        # Get captions for this image
        captions = image_captions.get(coco_image_id, [])
        
        # Extract detections (bounding boxes)
        detections = []
        if sample.ground_truth is not None:
            for detection in sample.ground_truth.detections:
                detections.append({
                    "label": detection.label,
                    "bounding_box": detection.bounding_box,
                    "confidence": detection.confidence if hasattr(detection, 'confidence') else None
                })
        
        # Extract segmentations if available
        segmentations = []
        if hasattr(sample, 'segmentations') and sample.segmentations is not None:
            for seg in sample.segmentations.detections:
                segmentations.append({
                    "label": seg.label,
                    "mask": seg.mask if hasattr(seg, 'mask') else None,
                    "bounding_box": seg.bounding_box if hasattr(seg, 'bounding_box') else None
                })
        
        # Store all data for this image
        image_data[sample_id] = {
            "image_path": image_path,
            "coco_image_id": coco_image_id,
            "captions": captions,
            "detections": detections,
            "segmentations": segmentations,
            "metadata": {
                "width": sample.metadata.width if sample.metadata else None,
                "height": sample.metadata.height if sample.metadata else None
            }
        }
    
    return image_data, dataset

# Execute the function
image_data, dataset = extract_data()

# Example: Access data for a specific image
for image_id, data in list(image_data.items())[:2]:  # Show first 2 images
    print(f"\nSample ID: {image_id}")
    print(f"COCO Image ID: {data['coco_image_id']}")
    print(f"Path: {data['image_path']}")
    print(f"Captions ({len(data['captions'])}): {data['captions']}")
    print(f"Number of detections: {len(data['detections'])}")
    print(f"Number of segmentations: {len(data['segmentations'])}")