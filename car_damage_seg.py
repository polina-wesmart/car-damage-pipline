from pathlib import Path
import json
import shutil
import argparse
from PIL import Image
from ultralytics import YOLO
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_image(img_dir: Path, filename: str) -> Path | None:
    direct = img_dir / filename
    if direct.exists():
        return direct

    matches = list(img_dir.rglob(Path(filename).name))
    return matches[0] if matches else None


def load_via_json(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))

    if isinstance(data, dict):
        return list(data.values())

    raise ValueError(f"Unsupported json format: {json_path}")


def extract_regions(item: dict):
    regions = item.get("regions", [])

    if isinstance(regions, dict):
        regions = list(regions.values())

    return regions


def get_filename(item: dict) -> str | None:
    return item.get("name") or item.get("filename") or item.get("file_name")


def polygon_to_yolo(region: dict, img_w: int, img_h: int, class_id: int = 0):
    xs = region.get("all_x", [])
    ys = region.get("all_y", [])

    if len(xs) < 3 or len(ys) < 3 or len(xs) != len(ys):
        return None

    coords = []
    for x, y in zip(xs, ys):
        x_norm = min(max(float(x) / img_w, 0.0), 1.0)
        y_norm = min(max(float(y) / img_h, 0.0), 1.0)
        coords.extend([x_norm, y_norm])

    return f"{class_id} " + " ".join(f"{v:.6f}" for v in coords)


def convert_split(
    json_path: Path,
    src_img_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    class_id: int = 0,
):
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    items = load_via_json(json_path)

    copied = 0
    no_image = 0
    no_regions = 0
    bad_regions = 0

    for item in items:
        filename = get_filename(item)
        if not filename:
            continue

        src_img = find_image(src_img_dir, filename)
        if src_img is None:
            no_image += 1
            continue

        with Image.open(src_img) as im:
            img_w, img_h = im.size

        regions = extract_regions(item)
        if not regions:
            no_regions += 1

        yolo_lines = []
        for region in regions:
            line = polygon_to_yolo(region, img_w, img_h, class_id=class_id)
            if line is None:
                bad_regions += 1
                continue
            yolo_lines.append(line)

        dst_img = out_img_dir / src_img.name
        dst_lbl = out_lbl_dir / f"{src_img.stem}.txt"

        shutil.copy2(src_img, dst_img)
        dst_lbl.write_text("\n".join(yolo_lines), encoding="utf-8")

        copied += 1

    print(f"\nConverted: {json_path.name}")
    print(f"Copied images: {copied}")
    print(f"Missing images: {no_image}")
    print(f"Images without regions: {no_regions}")
    print(f"Bad regions skipped: {bad_regions}")

    print(f"Loaded items from {json_path.name}: {len(items)}")
    if items:
        print("First filename:", get_filename(items[0]))
        print("First regions:", len(extract_regions(items[0])))


def create_data_yaml(out_dir: Path):
    data = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "damage"
        },
    }

    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print(f"\nCreated: {yaml_path}")
    return yaml_path


def train_model(
    data_yaml: Path,
    model_name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
):
    model = YOLO(model_name)

    model.train(
        task="segment",
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs/car_damage_seg",
        name="vehide_via_damage_seg",
        workers=8,
        patience=20,
        optimizer="auto",
        cos_lr=True,
        amp=True,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        degrees=3.0,
        translate=0.06,
        scale=0.25,
        perspective=0.0005,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.05,
        close_mosaic=10,
        verbose=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=str(Path.home() / "Work/data/car_damage_data"),
        help="Path to original dataset folder",
    )
    parser.add_argument(
        "--out",
        default=str(Path.home() / "Work/data/car_damage_yolo_seg"),
        help="Output YOLO segmentation dataset folder",
    )
    parser.add_argument("--model", default="yolo11m-seg.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    out = Path(args.out).expanduser()

    train_json = root / "0Train_via_annos.json"
    val_json = root / "0Val_via_annos.json"

    train_img_dir = root / "image"
    val_img_dir = root / "validation"

    if not train_json.exists():
        raise FileNotFoundError(train_json)
    if not val_json.exists():
        raise FileNotFoundError(val_json)
    if not train_img_dir.exists():
        raise FileNotFoundError(train_img_dir)
    if not val_img_dir.exists():
        raise FileNotFoundError(val_img_dir)

    convert_split(
        json_path=train_json,
        src_img_dir=train_img_dir,
        out_img_dir=out / "images/train",
        out_lbl_dir=out / "labels/train",
        class_id=0,
    )

    convert_split(
        json_path=val_json,
        src_img_dir=val_img_dir,
        out_img_dir=out / "images/val",
        out_lbl_dir=out / "labels/val",
        class_id=0,
    )

    data_yaml = create_data_yaml(out)

    if not args.skip_train:
        train_model(
            data_yaml=data_yaml,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
        )


if __name__ == "__main__":
    main()