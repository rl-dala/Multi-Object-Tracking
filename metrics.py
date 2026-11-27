from scipy.optimize import linear_sum_assignment
from collections import defaultdict
from torch.cuda import is_available, synchronize
from pathlib import Path
import numpy as np
import cv2
import time
import ultralytics
import motmetrics as mm
import pandas as pd
# ----- Метрики производительности -----

def benchmark(image_path, model: ultralytics.YOLO, max_frames, warmup_frames):
    image_paths = sorted([i for i in image_path.iterdir()
                          if i.is_file() 
                          and i.suffix.lower() in (".jpg", ".jpeg", ".png")][:max_frames+warmup_frames])
    device = 0 if is_available() else "cpu"
    
    for i in image_paths[:warmup_frames]:
        image = cv2.imread(str(i))
        if image is None:
            continue
        results = model.track(source=image,
                              device=device,
                              verbose=False,
                              persist=True,
                              tracker="bytetrack.yaml")[0]
    
    time_per_inference = [] # List to store the inference time for each frame
    time_per_prediction = [] # List to store the prediction time for each frame

    # Benchmarking the model on the remaining frames
    for i in image_paths[warmup_frames:]:
        image = cv2.imread(str(i))
        if image is None:
            continue
        if device != "cpu":
            synchronize() # Synchronize CUDA to ensure accurate timing
            
        start = time.perf_counter()
        results = model.track(source=image,
                              device=device,
                              verbose=False,
                              persist=True,
                              tracker="bytetrack.yaml")[0]
        
        if device != "cpu":
            synchronize() # Synchronize CUDA
            
        time_per_prediction.append((time.perf_counter() - start) * 1000) # Full end-to-end prediction time in milliseconds
        time_per_inference.append(results.speed['inference']) # Inference time in milliseconds


    if len(time_per_prediction) == 0:
        raise ValueError("No frames were processed. Please check the input images and model.")

    return time_per_inference, time_per_prediction

def benchmark_metrics(time_per_prediction, time_per_inference, method="prediction"):
    fps_pred = 1000 * len(time_per_prediction) / sum(time_per_prediction)
    fps_inf = 1000 * len(time_per_inference) / sum(time_per_inference)
    
    if method == "prediction":
        mean_latency = np.mean(time_per_prediction)
        median_latency = np.median(time_per_prediction)
        std_latency = np.std(time_per_prediction)
        _99_percintile_latency = np.quantile(time_per_prediction, 0.99)
    elif method == "inference":
        mean_latency = np.mean(time_per_inference)
        median_latency = np.median(time_per_inference)
        std_latency = np.std(time_per_inference)
        _99_percintile_latency = np.quantile(time_per_inference, 0.99)
    else:
        raise ValueError
    
    return fps_pred, fps_inf, mean_latency, median_latency, std_latency, _99_percintile_latency

def compute_metrics(gt_dirs, output_dir):
    result = defaultdict()
    for sequence_name in gt_dirs.iterdir():
        try:
            print(f"Processing sequence: {sequence_name.name}")
            gt_dir = sequence_name / "gt" / "gt.txt"
            track_dir = output_dir / sequence_name.name / "text.csv"
            summary = mm.evaluation.evaluate_motchallenge(gt_dir, track_dir, metrics=['idf1', 'idp', 'idr', 'num_false_positives', 'num_misses', 'num_switches', 'mota'])
            result[sequence_name.name] = summary
        except FileNotFoundError:
            print(f"File not found for sequence: {sequence_name.name}. Skipping this sequence.")
            continue
    return result

if __name__ == "__main__":
    gt_dirs = Path("./MOT16/train")
    output_dir = Path("./runs/mot_tracking")
    for k, v in compute_metrics(gt_dirs, output_dir).items():
        print(f"Metrics for {k}:")
        print(v)
