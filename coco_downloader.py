import fiftyone.zoo as foz

dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    label_types=["detections", "segmentations"],
    # classes=["person", "car", "truck", "traffic light"],
    max_samples=500,
    shuffle=True,
    seed=42,
)