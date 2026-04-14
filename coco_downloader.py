import fiftyone.zoo as foz
import os
import json
import pickle
import shutil

import config


def extract_data():
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="train",
        label_types=["detections", "segmentations"],
        # classes=["person", "car", "truck", "traffic light"],
        max_samples=config.SAMPLE_SIZE,
        shuffle=True,
        seed=42,
    )
    
    # Load COCO annotations to get captions
    fiftyone_dir = os.path.expanduser("~/fiftyone/coco-2017/")
    annotations_path = os.path.join(fiftyone_dir, "train/labels.json")
    captions_path = os.path.join(fiftyone_dir, "raw/captions_train2017.json")
    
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
        if sample.detections is not None:
            for detection in sample.detections.detections:
                detections.append({
                    "label": detection.label,
                    "bounding_box": detection.bounding_box,
                    "confidence": detection.confidence if hasattr(detection, "confidence") else None
                })
        
        # Extract segmentations if available
        segmentations = []
        if sample.segmentations is not None:
            for seg in sample.segmentations.detections:
                segmentations.append({
                    "label": seg.label,
                    "mask": seg.mask if hasattr(seg, "mask") else None,
                    "bounding_box": seg.bounding_box if hasattr(seg, "bounding_box") else None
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

if __name__ == "__main__":
    # Execute the function
    image_data, dataset = extract_data()

    with open("image_metadata.pkl", "wb") as f:
        pickle.dump(image_data, f)

    # Copy images into local images/ folder so pipeline.py can find them
    images_dir = "images"
    os.makedirs(images_dir, exist_ok=True)
    copied = 0
    for sample_id, data in image_data.items():
        src = data["image_path"]
        dst = os.path.join(images_dir, os.path.basename(src))
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied += 1
        # Update stored path to local relative path
        data["image_path"] = os.path.join(images_dir, os.path.basename(src))

    # Re-save metadata with updated local paths
    with open("image_metadata.pkl", "wb") as f:
        pickle.dump(image_data, f)

    print(f"Copied {copied} images to {images_dir}/")