from pathlib import Path
import argparse
import cv2
from ultralytics import YOLO


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_DAMAGE_MODEL = (
    "/home/polina/Work/CarDamage/runs/segment/runs/car_damage_seg/"
    "damage_seg_v3_merged_dataset/weights/best.pt"
)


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


def predict_damage_on_image(
    damage_model,
    image,
    conf=0.20,
    imgsz=1024,
    device="0",
):
    results = damage_model.predict(
        source=image,
        conf=conf,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    res = results[0]

    if res.boxes is None or res.masks is None:
        return []

    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    polygons = res.masks.xy

    img_area = image.shape[0] * image.shape[1]
    instances = []

    for box, score, cls_id, poly in zip(boxes, confs, clss, polygons):
        if poly is None or len(poly) < 3:
            continue

        poly_area = cv2.contourArea(poly.astype("float32"))
        area_ratio = poly_area / img_area if img_area > 0 else 0.0

        if area_ratio > 0.95:
            continue
        if area_ratio < 0.00005:
            continue

        instances.append({
            "box": [float(v) for v in box],
            "polygon": poly.copy(),
            "conf": float(score),
            "cls": int(cls_id),
        })

    return instances


def draw_result(image, instances, names=None):
    vis = image.copy()
    overlay = vis.copy()

    for inst in instances:
        poly = inst["polygon"].astype("int32")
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
    damage_model,
    output_dir,
    damage_conf,
    damage_imgsz,
    device,
    nms_iou,
):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read: {image_path}")
        return

    h, w = image.shape[:2]

    instances = predict_damage_on_image(
        damage_model=damage_model,
        image=image,
        conf=damage_conf,
        imgsz=damage_imgsz,
        device=device,
    )
    instances = nms_instances(instances, iou_thr=nms_iou)

    vis = draw_result(image, instances, names=damage_model.names)

    out_img = output_dir / "visualization" / image_path.name
    out_lbl = output_dir / "labels" / f"{image_path.stem}.txt"
    out_original = output_dir / "images" / image_path.name

    cv2.imwrite(str(out_img), vis)
    cv2.imwrite(str(out_original), image)
    save_yolo_seg_labels(out_lbl, instances, w, h, one_class=True)

    print(f"{image_path.name}: damages={len(instances)}")


def process_video(
    video_path,
    damage_model,
    output_dir,
    damage_conf,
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
            instances = predict_damage_on_image(
                damage_model=damage_model,
                image=frame,
                conf=damage_conf,
                imgsz=damage_imgsz,
                device=device,
            )
            instances = nms_instances(instances, iou_thr=nms_iou)

            vis = draw_result(
                image=frame,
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


def process_stream(
    stream_url,
    damage_model,
    output_dir,
    damage_conf,
    damage_imgsz,
    device,
    nms_iou,
    process_every_n_frames=5,
):
    cap = cv2.VideoCapture(stream_url)

    if not cap.isOpened():
        print(f"Could not open stream: {stream_url}")
        return

    frame_id = 0
    last_vis = None

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Lost stream, reconnecting...")
            cap.release()
            cap = cv2.VideoCapture(stream_url)
            continue

        if frame_id % process_every_n_frames == 0:
            instances = predict_damage_on_image(
                damage_model=damage_model,
                image=frame,
                conf=damage_conf,
                imgsz=damage_imgsz,
                device=device,
            )
            instances = nms_instances(instances, iou_thr=nms_iou)

            vis = draw_result(
                image=frame,
                instances=instances,
                names=damage_model.names,
            )

            last_vis = vis

            cv2.imwrite(
                str(output_dir / f"latest_stream_result_{frame_id}.jpg"),
                vis,
            )

            print(f"frame={frame_id}, damages={len(instances)}")
        else:
            vis = last_vis if last_vis is not None else frame

        frame_id += 1

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--damage-model", default=DEFAULT_DAMAGE_MODEL)
    parser.add_argument("--source")
    parser.add_argument("--stream", type=str, help="RTSP stream URL")
    parser.add_argument("--output", required=True)

    parser.add_argument("--damage-conf", type=float, default=0.20)
    parser.add_argument("--damage-imgsz", type=int, default=1024)
    parser.add_argument("--device", default="0")
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--process-every", type=int, default=5)

    args = parser.parse_args()

    output_dir = Path(args.output).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    damage_model = YOLO(args.damage_model)

    if args.stream:
        process_stream(
            stream_url=args.stream,
            damage_model=damage_model,
            output_dir=output_dir,
            damage_conf=args.damage_conf,
            damage_imgsz=args.damage_imgsz,
            device=args.device,
            nms_iou=args.nms_iou,
            process_every_n_frames=args.process_every,
        )
        return

    if not args.source:
        raise ValueError("Provide either --source or --stream")

    source = Path(args.source).expanduser()

    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)
    (output_dir / "visualization").mkdir(parents=True, exist_ok=True)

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
            damage_model=damage_model,
            output_dir=output_dir,
            damage_conf=args.damage_conf,
            damage_imgsz=args.damage_imgsz,
            device=args.device,
            nms_iou=args.nms_iou,
        )

    for video_path in video_paths:
        process_video(
            video_path=video_path,
            damage_model=damage_model,
            output_dir=output_dir,
            damage_conf=args.damage_conf,
            damage_imgsz=args.damage_imgsz,
            device=args.device,
            nms_iou=args.nms_iou,
            process_every_n_frames=args.process_every,
        )


if __name__ == "__main__":
    main()
