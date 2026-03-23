#!/usr/bin/env bash
set -euo pipefail

# Download MS-COCO 2017 images/annotations into a detectron2-friendly structure.
# Usage:
#   bash coco_dl.sh                # downloads val2017 + annotations into ./datasets/coco
#   DATA_DIR=/path/to/data bash coco_dl.sh train val test
# Notes:
#   - Requires curl and unzip.
#   - Splits supported: train, val, test (2017).

DATA_DIR="${DATA_DIR:-datasets}"
COCO_DIR="${DATA_DIR}/coco"
mkdir -p "${COCO_DIR}"

if [[ "$#" -gt 0 ]]; then
  SPLITS=("$@")
else
  SPLITS=("val")
fi

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Error: '$1' is required but not found." >&2
    exit 1
  fi
}

require_cmd curl
require_cmd unzip

download_zip() {
  local url="$1"
  local zip_path="$2"
  local target_dir="$3"

  if [[ -d "${target_dir}" ]]; then
    echo "Skip: ${target_dir} already exists."
    return 0
  fi

  echo "Downloading ${url}"
  curl -L "${url}" -o "${zip_path}"
  echo "Extracting ${zip_path}"
  unzip -q "${zip_path}" -d "${COCO_DIR}"
  rm -f "${zip_path}"
}

download_annotations() {
  local zip_path="${COCO_DIR}/annotations_trainval2017.zip"
  local target_dir="${COCO_DIR}/annotations"
  if [[ -d "${target_dir}" ]]; then
    echo "Skip: ${target_dir} already exists."
    return 0
  fi
  download_zip "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" "${zip_path}" "${target_dir}"
}

for split in "${SPLITS[@]}"; do
  case "${split}" in
    train)
      download_zip "http://images.cocodataset.org/zips/train2017.zip" "${COCO_DIR}/train2017.zip" "${COCO_DIR}/train2017"
      download_annotations
      ;;
    val)
      download_zip "http://images.cocodataset.org/zips/val2017.zip" "${COCO_DIR}/val2017.zip" "${COCO_DIR}/val2017"
      download_annotations
      ;;
    test)
      download_zip "http://images.cocodataset.org/zips/test2017.zip" "${COCO_DIR}/test2017.zip" "${COCO_DIR}/test2017"
      ;;
    *)
      echo "Warning: unknown split '${split}' (use train | val | test). Skipping."
      ;;
  esac
done

echo "Done. COCO data is under ${COCO_DIR}"
