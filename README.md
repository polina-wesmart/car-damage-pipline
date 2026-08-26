# Car Damage Pipeline

This repository contains scripts for car-damage segmentation, pseudo-label generation, dataset preparation, visualization, and manual label editing. Most of the Python files use YOLO segmentation models through `ultralytics` and save outputs such as labels, visualizations, frames, or processed videos.

## Main files

### `car_damage_seg.py`
Converts VIA polygon annotations into YOLO segmentation format and can also train a segmentation model.

Run:
```bash
python car_damage_seg.py --root ~/Work/data/car_damage_data --out ~/Work/data/car_damage_yolo_seg --model yolo11m-seg.pt --epochs 100 --imgsz 1280 --batch 4 --device 0 --name damage_seg_dataset
```

Convert only:
```bash
python car_damage_seg.py --root ~/Work/data/car_damage_data --out ~/Work/data/car_damage_yolo_seg --skip-train
```

Train only on an already converted dataset:
```bash
python car_damage_seg.py --root ~/Work/data/car_damage_data --out ~/Work/data/car_damage_yolo_seg --skip-convert
```

### `car_full_image_damage.py`
Runs damage segmentation directly on full images, videos, or a live stream and saves YOLO labels plus visualizations.

Run on a folder or image:
```bash
python car_full_image_damage.py --damage-model /path/to/best.pt --source /path/to/images_or_video --output output/full_image_run
```

Run on a stream:
```bash
python car_full_image_damage.py --damage-model /path/to/best.pt --stream rtsp://your-stream-url --output output/stream_run
```

### `car_roi_sliding_damage.py`
Detects the vehicle first, crops the vehicle ROI, then runs sliding-window damage segmentation on that ROI. Works on images, videos, or a stream.

Run:
```bash
python car_roi_sliding_damage.py --vehicle-model yolo11n.pt --damage-model /path/to/best.pt --source /path/to/images_or_video --output output/roi_sliding_run
```

Run on a stream:
```bash
python car_roi_sliding_damage.py --vehicle-model yolo11n.pt --damage-model /path/to/best.pt --stream rtsp://your-stream-url --output output/roi_stream_run
```

### `pseudo_label_yolo_seg.py`
Creates pseudo-labels for new images using an existing YOLO segmentation model.

Run:
```bash
python pseudo_label_yolo_seg.py --model /path/to/best.pt --source /path/to/new_images --out output/pseudo_labels
```

Keep original predicted classes:
```bash
python pseudo_label_yolo_seg.py --model /path/to/best.pt --source /path/to/new_images --out output/pseudo_labels --keep-classes
```

### `yolo_seg_editor.py`
Opens a local editor for reviewing and manually fixing YOLO segmentation polygons.

Run:
```bash
python yolo_seg_editor.py --images /path/to/images --labels /path/to/labels --class_id 0
```

### `main.py`
Batch inference helper with hardcoded paths for one local dataset and one trained model. It saves original images, visualizations, and YOLO segmentation labels.

Run:
```bash
python main.py
```

Note: this file currently uses fixed absolute paths inside the script, so you may need to edit `MODEL_PATH`, `SOURCE_DIR`, and `OUTPUT_DIR` before running it on another machine.

## C++ files

### `car_full_image_damage.cpp`
C++ version of full-image damage segmentation. It expects an ONNX segmentation model and uses OpenCV DNN.

Compile:
```bash
g++ -std=c++17 car_full_image_damage.cpp -o car_full_image_damage_cpp `pkg-config --cflags --libs opencv4`
```

Run:
```bash
./car_full_image_damage_cpp --damage-model /path/to/model.onnx --source /path/to/images_or_video --output output/cpp_full_image_run
```

Stream mode:
```bash
./car_full_image_damage_cpp --damage-model /path/to/model.onnx --stream rtsp://your-stream-url --output output/cpp_stream_run
```

### `car_roi_sliding_damage.cpp`
Partial C++ port of the ROI sliding pipeline.

Compile:
```bash
g++ -std=c++17 car_roi_sliding_damage.cpp -o car_roi_sliding_damage_cpp `pkg-config --cflags --libs opencv4`
```

Current status:
- The file parses CLI arguments and compiles.
- Vehicle inference and damage segmentation backends are still marked as not implemented in C++.
- It needs an ONNX/OpenCV DNN or TensorRT inference backend before it can be used for real predictions.

## Requirements

Python:
```bash
pip install ultralytics opencv-python pillow pyyaml numpy
```

C++:
```bash
sudo apt install g++ pkg-config libopencv-dev
```

## Output

Depending on the script, outputs may include:
- `images/` copied source images
- `labels/` YOLO segmentation label files
- `visualization/` images with predicted masks
- `visualization_videos/` processed videos
- `frames/` extracted video frames
