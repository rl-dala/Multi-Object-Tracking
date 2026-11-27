from collections import defaultdict
from pathlib import Path
import csv
import cv2

import torch
from ultralytics import YOLO
import metrics

data_dir = Path("./MOT16/train")
output_dir = Path("./runs/mot_tracking")

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO("yolo11n.pt")

sequences = sorted(path for path in data_dir.glob("*MOT16-*") if (path / "img1").is_dir())

if not sequences:
    raise FileNotFoundError(f"No MOT16 dataset found in {data_dir}")

for sequence in sequences:
    track_history = defaultdict(list)  # Dictionary to store track history for each frame, track ID and positions
    image_dir = sequence / "img1"
    image_paths = sorted(image_dir.glob("*.jpg"))
    
    if not image_paths:
        print(f"Skipping {sequence.name}: no images")
        continue
    
    print(f"Processing {sequence.name} with {len(image_paths)} images")
    
    if model.predictor is not None:
        for tracker in getattr(model.predictor, "trackers", []):
            tracker.reset()
    
    sequence_output_dir = output_dir / sequence.name
    sequence_output_dir.mkdir(parents=True, exist_ok=True)
    
    for image_path in image_paths:
        result = model.track(source=str(image_path),
                             device=device,
                             verbose=False,
                             persist=True,
                             tracker="bytetrack.yaml",
                             classes=[0],
                             conf=0.1
                             )[0]
        
        # Visualize the result on the frame
        image = result.plot(conf=False)
        output_file = sequence_output_dir / image_path.name
        
        if result.boxes and result.boxes.is_track:
            boxes_center = result.boxes.xywh.cpu()
            boxes = result.boxes.xyxy.cpu()
            confidences = result.boxes.conf.cpu()
            class_ids = result.boxes.cls.cpu().int().tolist()
            track_ids = result.boxes.id.int().cpu().tolist()
            frame_number = int(image_path.stem)
            
            for box_corners, box_center, confidence, class_id,track_id in zip(boxes, boxes_center, confidences, class_ids, track_ids):
                x_left, y_left, _, _ = box_corners
                _, _, w, h = box_center
                track = track_history[track_id]
                track.append((frame_number,
                              float(x_left), float(y_left),
                              float(w), float(h),
                              float(confidence), int(class_id)))  # x, y center point

        if not cv2.imwrite(str(output_file), image):
            raise RuntimeError(f"Failed to save image {output_file}")
        
    print(f"Saved image to {sequence_output_dir}")
    
    with open(sequence_output_dir / f"text.csv", "w") as csvfile:
        writer = csv.writer(csvfile)
        # writer.writerow(['FrameId', 'Id', 'X', 'Y', 'Width', 'Height', 'Confidence', 'ClassId', 'Visibility']) # Commented out header to match the expected format for MOTmetrics
        for track_id, positions in track_history.items():
            for frame_number,x_left, y_left, w, h, confidence, class_id in positions:
                writer.writerow([frame_number, track_id,
                                 x_left, y_left, w, h,
                                 confidence, class_id, 1.0])
    print(f"CSV results saved to {sequence_output_dir / sequence.name}.csv")
    
gt_dirs = Path("./MOT16/train")
output_dir = Path("./runs/mot_tracking")

for k, v in metrics.compute_metrics(gt_dirs, output_dir).items():
    print(f"Metrics for {k}:")
    print(v)