
from pathlib import Path
from collections import Counter
import random
import shutil

from PIL import Image

# ============================================================
# PLASTICSENSE DATASET PREPARATION
# ============================================================

SOURCE = Path(r"D:\PlasticSense\train")

# Creates a NEW folder so existing prepared datasets are safe.
OUTPUT = Path(r"D:\PlasticSense\prepared_dataset_v3")

CLASS_NAMES = [
    "PET",
    "HDPE",
    "PVC",
    "LDPE",
    "PP",
    "PS",
    "OTHER",
]

SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_classes():
    """Read and display the original class file."""
    classes_file = SOURCE / "_classes.txt"

    if not classes_file.is_file():
        raise FileNotFoundError(
            f"Classes file not found: {classes_file}"
        )

    print("\nOriginal class file:")
    print(classes_file.read_text(encoding="utf-8-sig"))


def parse_annotations():
    """Parse source annotations and convert bounding boxes to YOLO format."""
    annotations_file = SOURCE / "_annotations.txt"

    if not annotations_file.is_file():
        raise FileNotFoundError(
            f"Annotations file not found: {annotations_file}"
        )

    records = {}
    class_counts = Counter()
    negative_count = 0
    skipped_count = 0

    with annotations_file.open(
        "r", encoding="utf-8-sig"
    ) as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.strip().split()

            if not parts:
                continue

            filename = parts[0]
            image_path = SOURCE / filename

            if not image_path.is_file():
                print(
                    f"WARNING: Missing image on line "
                    f"{line_number}: {filename}"
                )
                skipped_count += 1
                continue

            try:
                with Image.open(image_path) as image:
                    image_width, image_height = image.size

                if image_width <= 0 or image_height <= 0:
                    raise ValueError("Invalid image dimensions")

                yolo_boxes = []

                for item in parts[1:]:
                    values = item.split(",")

                    if len(values) != 5:
                        raise ValueError(
                            f"Expected 5 values in {item!r}"
                        )

                    x1, y1, x2, y2 = map(
                        float, values[:4]
                    )

                    raw_class_id = float(values[4])

                    if not raw_class_id.is_integer():
                        raise ValueError(
                            f"Non-integer class ID: {values[4]}"
                        )

                    class_id = int(raw_class_id)

                    # Do not guess the original class mapping.
                    if not 0 <= class_id < len(CLASS_NAMES):
                        raise ValueError(
                            f"Class ID {class_id} is outside "
                            f"the expected range 0-"
                            f"{len(CLASS_NAMES) - 1}"
                        )

                    # Clip coordinates to image boundaries.
                    x1 = max(0.0, min(x1, image_width))
                    x2 = max(0.0, min(x2, image_width))
                    y1 = max(0.0, min(y1, image_height))
                    y2 = max(0.0, min(y2, image_height))

                    # Ignore invalid or zero-area boxes.
                    if x2 <= x1 or y2 <= y1:
                        continue

                    x_center = ((x1 + x2) / 2) / image_width
                    y_center = ((y1 + y2) / 2) / image_height
                    box_width = (x2 - x1) / image_width
                    box_height = (y2 - y1) / image_height

                    yolo_boxes.append(
                        f"{class_id} "
                        f"{x_center:.6f} "
                        f"{y_center:.6f} "
                        f"{box_width:.6f} "
                        f"{box_height:.6f}"
                    )

                    class_counts[class_id] += 1

                # Keep images even when they contain no valid boxes.
                records[filename] = yolo_boxes

                if not yolo_boxes:
                    negative_count += 1

            except Exception as error:
                print(
                    f"WARNING: Skipping {filename}: {error}"
                )
                skipped_count += 1

    if len(records) < 3:
        raise RuntimeError(
            f"Only {len(records)} usable images found."
        )

    print("\nAnnotation summary:")
    print("Usable images:", len(records))
    print("Images without boxes:", negative_count)
    print("Skipped images:", skipped_count)
    print("Bounding boxes per class:")

    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"  {class_id}: {class_name} = "
            f"{class_counts[class_id]}"
        )

    return records


def split_dataset(records):
    """Split images reproducibly into train, validation and test."""
    filenames = sorted(records.keys())
    random.Random(SEED).shuffle(filenames)

    total = len(filenames)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    splits = {
        "train": filenames[:train_end],
        "val": filenames[train_end:val_end],
        "test": filenames[val_end:],
    }

    if any(len(files) == 0 for files in splits.values()):
        raise RuntimeError(
            "A dataset split is empty. Add more source images."
        )

    print("\nDataset split:")
    for split_name, files in splits.items():
        print(f"  {split_name}: {len(files)} images")

    return splits


def write_dataset(records, splits):
    """Write images, YOLO labels and data.yaml."""
    if OUTPUT.exists():
        raise FileExistsError(
            f"\nOutput folder already exists:\n{OUTPUT}\n"
            "Nothing was overwritten. Choose a new OUTPUT "
            "folder name or inspect the existing folder first."
        )

    # Validate source images before creating output.
    OUTPUT.mkdir(parents=True)

    try:
        for split_name, filenames in splits.items():
            image_dir = OUTPUT / "images" / split_name
            label_dir = OUTPUT / "labels" / split_name

            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)

            for filename in filenames:
                source_image = SOURCE / filename
                destination_image = image_dir / filename

                shutil.copy2(source_image, destination_image)

                label_filename = Path(filename).stem + ".txt"
                label_path = label_dir / label_filename

                # Empty label file = image with no objects.
                label_path.write_text(
                    "\n".join(records[filename])
                    + ("\n" if records[filename] else ""),
                    encoding="utf-8",
                )

        yaml_lines = [
            f"path: '{OUTPUT.as_posix()}'",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "names:",
        ]

        for index, name in enumerate(CLASS_NAMES):
            yaml_lines.append(f"  {index}: {name}")

        (OUTPUT / "data.yaml").write_text(
            "\n".join(yaml_lines) + "\n",
            encoding="utf-8",
        )

    except Exception:
        # Remove only this newly created output folder if writing fails.
        shutil.rmtree(OUTPUT, ignore_errors=True)
        raise

    print("\nPlasticSense dataset preparation complete!")
    print("Dataset folder:", OUTPUT)
    print("Configuration:", OUTPUT / "data.yaml")


def main():
    print("=== PlasticSense Dataset Preparation ===")

    if not SOURCE.is_dir():
        raise FileNotFoundError(
            f"Source dataset folder not found: {SOURCE}"
        )

    read_classes()

    print(
        "\nIMPORTANT: Confirm the source annotation IDs "
        "match the expected zero-based class mapping."
    )

    records = parse_annotations()
    splits = split_dataset(records)
    write_dataset(records, splits)


if __name__ == "__main__":
    main()
