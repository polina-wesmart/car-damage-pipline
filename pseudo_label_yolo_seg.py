from pathlib import Path
import argparse
import shutil

import cv2
import numpy as np
from ultralytics import YOLO


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def yolo_seg_line_from_polygon(cls_id, polygon, img_w, img_h):
    """
    polygon: Nx2 array in pixel coordinates
    returns YOLO segmentation line:
    cls x1 y1 x2 y2 ...
    """
    coords = []

    for x, y in polygon:
        x_norm = min(max(float(x) / img_w, 0.0), 1.0)
        y_norm = min(max(float(y) / img_h, 0.0), 1.0)
        coords.extend([x_norm, y_norm])

    if len(coords) < 6:
        return None

    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in coords)


def predict_and_save(
    model,
    image_path: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    out_vis_dir: Path,
    conf: float,
    imgsz: int,
    device: str,
    one_class: bool = True,
):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read image: {image_path}")
        return

    img_h, img_w = image.shape[:2]

    results = model.predict(
        source=str(image_path),
        conf=conf,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    res = results[0]

    label_lines = []

    if res.masks is not None and res.boxes is not None:
        polygons = res.masks.xy
        clss = res.boxes.cls.cpu().numpy().astype(int)

        for poly, cls_id in zip(polygons, clss):
            if poly is None or len(poly) < 3:
                continue

            if one_class:
                cls_id = 0

            line = yolo_seg_line_from_polygon(
                cls_id=cls_id,
                polygon=poly,
                img_w=img_w,
                img_h=img_h,
            )

            if line is not None:
                label_lines.append(line)

    # save original image copy
    out_img_path = out_images_dir / image_path.name
    shutil.copy2(image_path, out_img_path)

    # save YOLO segmentation txt
    out_label_path = out_labels_dir / f"{image_path.stem}.txt"
    out_label_path.write_text("\n".join(label_lines), encoding="utf-8")

    # save visualization
    vis = res.plot()
    out_vis_path = out_vis_dir / image_path.name
    cv2.imwrite(str(out_vis_path), vis)

    print(
        f"{image_path.name}: "
        f"{len(label_lines)} masks -> "
        f"{out_label_path.name}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--source", required=True, help="Folder with new images")
    parser.add_argument("--out", required=True, help="Output pseudo-labeled dataset folder")

    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default="0")
    parser.add_argument("--keep-classes", action="store_true")

    args = parser.parse_args()

    model = YOLO(args.model)

    source = Path(args.source).expanduser()
    out = Path(args.out).expanduser()

    out_images_dir = out / "images"
    out_labels_dir = out / "labels"
    out_vis_dir = out / "visualization"

    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    out_vis_dir.mkdir(parents=True, exist_ok=True)

    image_paths = [
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]

    print(f"Found {len(image_paths)} images")

    for image_path in image_paths:
        predict_and_save(
            model=model,
            image_path=image_path,
            out_images_dir=out_images_dir,
            out_labels_dir=out_labels_dir,
            out_vis_dir=out_vis_dir,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            one_class=not args.keep_classes,
        )


if __name__ == "__main__":
    main()