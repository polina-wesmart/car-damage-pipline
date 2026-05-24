from pathlib import Path
import argparse
import cv2
import numpy as np
from ultralytics import YOLO


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


COCO_VEHICLE_NAMES = {"car", "truck", "bus", "motorcycle"}


def expand_box(box, img_w, img_h, pad=0.08):
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1

    x1 = max(0, int(x1 - bw * pad))
    y1 = max(0, int(y1 - bh * pad))
    x2 = min(img_w, int(x2 + bw * pad))
    y2 = min(img_h, int(y2 + bh * pad))

    return x1, y1, x2, y2


def find_vehicle_roi(vehicle_model, image, conf=0.25, imgsz=960, device="0"):
    h, w = image.shape[:2]

    results = vehicle_model.predict(
        source=image,
        conf=conf,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    res = results[0]

    if res.boxes is None:
        return (0, 0, w, h)

    best_box = None
    best_area = 0

    names = res.names

    for box, cls_id, score in zip(
        res.boxes.xyxy.cpu().numpy(),
        res.boxes.cls.cpu().numpy().astype(int),
        res.boxes.conf.cpu().numpy(),
    ):
        cls_name = names[int(cls_id)]

        if cls_name not in COCO_VEHICLE_NAMES:
            continue

        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)

        if area > best_area:
            best_area = area
            best_box = box

    if best_box is None:
        return (0, 0, w, h)

    return expand_box(best_box, w, h, pad=0.08)


def generate_tiles(image, tile_size=1024, overlap=256):
    h, w = image.shape[:2]
    stride = tile_size - overlap

    if h <= tile_size and w <= tile_size:
        yield image.copy(), 0, 0
        return

    xs = list(range(0, max(w - tile_size, 0) + 1, stride))
    ys = list(range(0, max(h - tile_size, 0) + 1, stride))

    if not xs or xs[-1] != max(w - tile_size, 0):
        xs.append(max(w - tile_size, 0))
    if not ys or ys[-1] != max(h - tile_size, 0):
        ys.append(max(h - tile_size, 0))

    for y in ys:
        for x in xs:
            tile = image[y:y + tile_size, x:x + tile_size].copy()
            yield tile, x, y


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


def nms_instances(instances, iou_thr=0.5):
    instances = sorted(instances, key=lambda x: x["conf"], reverse=True)
    kept = []

    while instances:
        cur = instances.pop(0)
        kept.append(cur)

        instances = [
            inst for inst in instances
            if box_iou(cur["box"], inst["box"]) < iou_thr
        ]

    return kept


def predict_damage_on_roi(
    damage_model,
    image,
    roi,
    tile_size=1024,
    overlap=256,
    conf=0.25,
    imgsz=1024,
    device="0",
):
    x1_roi, y1_roi, x2_roi, y2_roi = roi
    roi_img = image[y1_roi:y2_roi, x1_roi:x2_roi].copy()

    all_instances = []

    for tile, x_tile, y_tile in generate_tiles(roi_img, tile_size, overlap):
        results = damage_model.predict(
            source=tile,
            conf=conf,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        res = results[0]

        if res.boxes is None or res.masks is None:
            continue

        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        polygons = res.masks.xy

        for box, score, cls_id, poly in zip(boxes, confs, clss, polygons):
            if poly is None or len(poly) < 3:
                continue

            global_box = [
                float(box[0] + x_tile + x1_roi),
                float(box[1] + y_tile + y1_roi),
                float(box[2] + x_tile + x1_roi),
                float(box[3] + y_tile + y1_roi),
            ]

            global_poly = poly.copy()
            global_poly[:, 0] += x_tile + x1_roi
            global_poly[:, 1] += y_tile + y1_roi

            all_instances.append({
                "box": global_box,
                "polygon": global_poly,
                "conf": float(score),
                "cls": int(cls_id),
            })

    return all_instances


def draw_result(image, roi, instances, names=None):
    vis = image.copy()
    overlay = vis.copy()

    x1, y1, x2, y2 = roi
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 3)

    for inst in instances:
        poly = inst["polygon"].astype(np.int32)
        box = list(map(int, inst["box"]))
        conf = inst["conf"]
        cls_id = inst["cls"]

        color = (0, 0, 255)

        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(vis, [poly], True, color, 2)
        cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), color, 2)

        label = names.get(cls_id, str(cls_id)) if names else str(cls_id)
        text = f"{label} {conf:.2f}"

        cv2.putText(
            vis,
            text,
            (box[0], max(20, box[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)
    return vis


def save_yolo_seg_labels(label_path, instances, img_w, img_h, one_class=True):
    lines = []

    for inst in instances:
        cls_id = 0 if one_class else inst["cls"]

        coords = []
        for x, y in inst["polygon"]:
            coords.append(min(max(float(x) / img_w, 0.0), 1.0))
            coords.append(min(max(float(y) / img_h, 0.0), 1.0))

        if len(coords) >= 6:
            line = f"{cls_id} " + " ".join(f"{v:.6f}" for v in coords)
            lines.append(line)

    label_path.write_text("\n".join(lines), encoding="utf-8")


def process_image(
    image_path,
    vehicle_model,
    damage_model,
    output_dir,
    tile_size,
    overlap,
    vehicle_conf,
    damage_conf,
    vehicle_imgsz,
    damage_imgsz,
    device,
    nms_iou,
):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read: {image_path}")
        return

    h, w = image.shape[:2]

    roi = find_vehicle_roi(
        vehicle_model=vehicle_model,
        image=image,
        conf=vehicle_conf,
        imgsz=vehicle_imgsz,
        device=device,
    )

    instances = predict_damage_on_roi(
        damage_model=damage_model,
        image=image,
        roi=roi,
        tile_size=tile_size,
        overlap=overlap,
        conf=damage_conf,
        imgsz=damage_imgsz,
        device=device,
    )

    instances = nms_instances(instances, iou_thr=nms_iou)

    vis = draw_result(image, roi, instances, names=damage_model.names)

    out_img = output_dir / "visualization" / image_path.name
    out_lbl = output_dir / "labels" / f"{image_path.stem}.txt"
    out_original = output_dir / "images" / image_path.name

    cv2.imwrite(str(out_img), vis)
    cv2.imwrite(str(out_original), image)

    save_yolo_seg_labels(out_lbl, instances, w, h, one_class=True)

    print(f"{image_path.name}: ROI={roi}, damages={len(instances)}")

def process_video(
    video_path,
    vehicle_model,
    damage_model,
    output_dir,
    tile_size,
    overlap,
    vehicle_conf,
    damage_conf,
    vehicle_imgsz,
    damage_imgsz,
    device,
    nms_iou,
    process_every_n_frames=5,
):
    video_path = Path(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    vis_dir = output_dir / "visualization_videos"
    labels_dir = output_dir / "labels" / video_path.stem
    frames_dir = output_dir / "frames" / video_path.stem

    vis_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    out_video_path = vis_dir / f"{video_path.stem}_damage.mp4"

    writer = cv2.VideoWriter(
        str(out_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    frame_id = 0
    last_vis = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % process_every_n_frames == 0:
            roi = find_vehicle_roi(
                vehicle_model=vehicle_model,
                image=frame,
                conf=vehicle_conf,
                imgsz=vehicle_imgsz,
                device=device,
            )

            instances = predict_damage_on_roi(
                damage_model=damage_model,
                image=frame,
                roi=roi,
                tile_size=tile_size,
                overlap=overlap,
                conf=damage_conf,
                imgsz=damage_imgsz,
                device=device,
            )

            instances = nms_instances(instances, iou_thr=nms_iou)

            vis = draw_result(
                image=frame,
                roi=roi,
                instances=instances,
                names=damage_model.names,
            )

            frame_name = f"frame_{frame_id:06d}.jpg"
            label_name = f"frame_{frame_id:06d}.txt"

            cv2.imwrite(str(frames_dir / frame_name), frame)

            save_yolo_seg_labels(
                label_path=labels_dir / label_name,
                instances=instances,
                img_w=w,
                img_h=h,
                one_class=True,
            )

            last_vis = vis
            print(f"{video_path.name} frame {frame_id}: {len(instances)} damages")

        else:
            vis = last_vis if last_vis is not None else frame

        writer.write(vis)
        frame_id += 1

    cap.release()
    writer.release()

    print(f"Saved video: {out_video_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--vehicle-model", default="yolo11n.pt")
    parser.add_argument("--damage-model", required=True)

    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=256)

    parser.add_argument("--vehicle-conf", type=float, default=0.25)
    parser.add_argument("--damage-conf", type=float, default=0.25)

    parser.add_argument("--vehicle-imgsz", type=int, default=960)
    parser.add_argument("--damage-imgsz", type=int, default=1024)

    parser.add_argument("--device", default="0")
    parser.add_argument("--nms-iou", type=float, default=0.5)

    parser.add_argument("--process-every", type=int, default=5)

    args = parser.parse_args()

    source = Path(args.source).expanduser()
    output_dir = Path(args.output).expanduser()

    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)
    (output_dir / "visualization").mkdir(parents=True, exist_ok=True)

    vehicle_model = YOLO(args.vehicle_model)
    damage_model = YOLO(args.damage_model)

    """if source.is_file():
        image_paths = [source]
    else:
        image_paths = [
            p for p in source.rglob("*")
            if p.suffix.lower() in IMG_EXTS
        ]

    print(f"Found images: {len(image_paths)}")

    for image_path in image_paths:
        process_image(
            image_path=image_path,
            vehicle_model=vehicle_model,
            damage_model=damage_model,
            output_dir=output_dir,
            tile_size=args.tile_size,
            overlap=args.overlap,
            vehicle_conf=args.vehicle_conf,
            damage_conf=args.damage_conf,
            vehicle_imgsz=args.vehicle_imgsz,
            damage_imgsz=args.damage_imgsz,
            device=args.device,
            nms_iou=args.nms_iou,
        )"""
    if source.is_file():
        if source.suffix.lower() in IMG_EXTS:
            image_paths = [source]
            video_paths = []
        elif source.suffix.lower() in VIDEO_EXTS:
            image_paths = []
            video_paths = [source]
        else:
            raise ValueError(f"Unsupported file type: {source}")
    else:
        image_paths = [
            p for p in source.rglob("*")
            if p.suffix.lower() in IMG_EXTS
        ]
        video_paths = [
            p for p in source.rglob("*")
            if p.suffix.lower() in VIDEO_EXTS
        ]

    print(f"Found images: {len(image_paths)}")
    print(f"Found videos: {len(video_paths)}")

    for image_path in image_paths:
        process_image(
            image_path=image_path,
            vehicle_model=vehicle_model,
            damage_model=damage_model,
            output_dir=output_dir,
            tile_size=args.tile_size,
            overlap=args.overlap,
            vehicle_conf=args.vehicle_conf,
            damage_conf=args.damage_conf,
            vehicle_imgsz=args.vehicle_imgsz,
            damage_imgsz=args.damage_imgsz,
            device=args.device,
            nms_iou=args.nms_iou,
        )

    for video_path in video_paths:
        process_video(
            video_path=video_path,
            vehicle_model=vehicle_model,
            damage_model=damage_model,
            output_dir=output_dir,
            tile_size=args.tile_size,
            overlap=args.overlap,
            vehicle_conf=args.vehicle_conf,
            damage_conf=args.damage_conf,
            vehicle_imgsz=args.vehicle_imgsz,
            damage_imgsz=args.damage_imgsz,
            device=args.device,
            nms_iou=args.nms_iou,
            process_every_n_frames=args.process_every,
        )


if __name__ == "__main__":
    main()