# Flax Cellpose Workflow

This project combines flax images, improves image contrast, predicts flax
instances, prepares CVAT annotations, and trains a Cellpose model.

All paths are relative to this `Cellpose` folder. The complete folder can be
moved to another computer without changing the paths in the code.

## 1. Requirements

- Windows 10 or 11, 64-bit
- Python 3.12, 64-bit
- At least 8 GB RAM
- At least 5 GB free disk space
- A GPU is recommended for training, but CPU operation is supported

Training and prediction are much slower on a CPU. A model file is about
1.2 GB.

## 2. Environment setup

Open PowerShell in the `Cellpose` folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch cellpose==4.2.1.1 opencv-python numpy pillow scipy tifffile
```

Check the installation:

```powershell
python -c "import cv2, numpy, scipy, tifffile, torch; from cellpose import models; print('Environment OK')"
```

The first training run may download the Cellpose base model `cpsam_v2`.
Internet access is required if it is not already cached.

## 3. Project structure

```text
Cellpose/
|-- all_flax_pictures/
|   |-- Combine_picture_fusion.py   Combine each two-image pair
|   `-- image_enforce.py            Improve contrast and distribute images
|-- predict/
|   |-- image_for_predict/          Images to predict
|   |-- model_predict_results/      Prediction JSON files and previews
|   `-- predict_cellpose_halfscale.py
|-- CVAT/
|   |-- Flax Annotation CVAT Manual .pdf
|   `-- output/
|       |-- label/                   Extracted CVAT exports
|       |-- tif_for_training/        Converted Cellpose masks
|       `-- convert_mask_tif.py
|-- training/
|   |-- training_image_masks/        Training images and matching masks
|   |-- train_cellpose.py            Shared training code
|   `-- train_cellpose_halfscale.py  Normal training entry point
|-- models/                           Trained models and reports
`-- centaure_hpc/                     Optional HPC version; not needed locally
```

Do not rename these folders.

## 4. Complete workflow

Run all commands from the `Cellpose` folder.

### Step 1: Add the two source images

Place each image pair in `all_flax_pictures`.

The names must follow this pattern:

```text
1.tif
1-1.tif
```

The two images must have the same width and height.

### Step 2: Combine the image pair

```powershell
python all_flax_pictures/Combine_picture_fusion.py
```

Output:

```text
all_flax_pictures/1C.tif
```

The script automatically processes every `name.tif` and `name-name.tif` pair.

### Step 3: Improve image contrast

```powershell
python all_flax_pictures/image_enforce.py
```

Each enhanced image is written to both locations:

```text
training/training_image_masks/1C.png
predict/image_for_predict/1C.png
```

The script processes every `*C.tif` file in `all_flax_pictures`.

### Step 4: Predict initial annotations

```powershell
python predict/predict_cellpose_halfscale.py
```

Default input:

```text
predict/image_for_predict/
```

Default model:

```text
models/flax_cellpose_2C_4C_halfscale
```

Outputs:

```text
predict/model_predict_results/annotations/1C.json
predict/model_predict_results/previews/1C_overlay.png
```

The JSON file is the initial annotation for CVAT. Always use the JSON file
with the same name as the image.

To predict only one image:

```powershell
python predict/predict_cellpose_halfscale.py predict/image_for_predict/1C.png
```

To use another model:

```powershell
python predict/predict_cellpose_halfscale.py --model models/my_new_model
```

### Step 5: Correct annotations in CVAT

See `CVAT/Flax Annotation CVAT Manual .pdf` for screenshots.

Use these settings:

1. Upload the PNG image from `predict/image_for_predict`.
2. Import the matching JSON from `model_predict_results/annotations`.
3. Select CVAT import format **COCO 1.0**.
4. Correct the flax polygons.
5. Export the job as **Segmentation mask 1.1**.
6. Extract the downloaded ZIP under `CVAT/output/label`.

The required file must be inside a `SegmentationObject` folder, for example:

```text
CVAT/output/label/cell_pose_1C/SegmentationObject/1C.png
```

Do not use the image from `SegmentationClass`.

### Step 6: Convert the CVAT mask

```powershell
python CVAT/output/convert_mask_tif.py
```

Output:

```text
CVAT/output/tif_for_training/1C_masks.tif
```

Copy the new `*_masks.tif` file into:

```text
training/training_image_masks/
```

The training image and mask must have matching names:

```text
1C.png
1C_masks.tif
```

Keep only one source image per name in the training folder. For example, do
not keep both `1C.png` and `1C.jpg` beside `1C_masks.tif`.

To convert only one image, temporarily move all other extracted CVAT export
folders outside `CVAT/output/label`. Keep only the export for the required
image, for example:

```text
CVAT/output/label/cell_pose_1C/SegmentationObject/1C.png
```

Then run the same conversion command:

```powershell
python CVAT/output/convert_mask_tif.py
```

Only the remaining image is converted. After conversion, move the other CVAT
export folders back into `CVAT/output/label` if they are still needed.

### Step 7: Train the model

Check the training and validation image names before starting. See
[Training customization](#6-training-customization).

Run:

```powershell
python training/train_cellpose_halfscale.py
```

Default outputs:

```text
models/flax_cellpose_2C_4C_halfscale
models/flax_cellpose_2C_4C_halfscale_training_report/
```

The report contains the settings, data summary, losses, log, and mask
alignment previews.

### Step 8: Test the new model

Place an image that was not used for training in `predict/image_for_predict`,
then run:

```powershell
python predict/predict_cellpose_halfscale.py --model models/flax_cellpose_2C_4C_halfscale
```

Review the new overlay in `predict/model_predict_results/previews`.

## 5. Model naming

Open `training/train_cellpose_halfscale.py` and change:

```python
MODEL_NAME = "flax_cellpose_2C_4C_halfscale"
```

Example:

```python
MODEL_NAME = "flax_cellpose_v2"
```

The model and report folder will use the new name automatically.

Use the new name during prediction:

```powershell
python predict/predict_cellpose_halfscale.py --model models/flax_cellpose_v2
```

To make it the permanent prediction default, also change `DEFAULT_MODEL` in
`predict/predict_cellpose_halfscale.py`.

Important: training with an existing model name may replace that model. Back
up the old model or choose a new name before training.

## 6. Training customization

Edit `training/train_cellpose_halfscale.py`.

### Training and validation images

The current experiment uses `2C` and `4C` for training and `1C` for
validation:

```python
"--train-stems",
"2C",
"4C",
"--test-dir",
str(DATA_DIR),
"--test-stems",
"1C",
```

Example using `2C`, `3C`, `4C`, and `5C` for training:

```python
"--train-stems",
"2C",
"3C",
"4C",
"5C",
"--test-dir",
str(DATA_DIR),
"--test-stems",
"1C",
```

Every listed name must have both a PNG image and a `*_masks.tif` file. Do not
use the same image for both training and validation.

### Training length

The default values are:

```python
"--epochs",
"100",
"--samples-per-epoch",
"32",
```

More epochs take longer. Keep the defaults unless a model specialist requests
a change.

## 7. Image size customization

The default original image size is `2448 x 1920`. Prediction fails if the
input size is different.

For another image size, update all of these values:

- `ORIGINAL_SIZE` in `predict/predict_cellpose_halfscale.py`
- `TARGET_SIZE` in `predict/predict_cellpose_halfscale.py`
- `TARGET_WIDTH` and `TARGET_HEIGHT` in
  `training/train_cellpose_halfscale.py`

Normally the target width and height should be half of the original size.

## 8. Optional prediction settings

Settings can be supplied without editing the code:

```powershell
python predict/predict_cellpose_halfscale.py `
  --model models/my_new_model `
  --min-size 15 `
  --flow-threshold 0.4 `
  --cellprob-threshold 0.0
```

Keep the default values unless prediction quality is being reviewed by a
model specialist.

## 9. Important rules

- Do not rename the project folders.
- Keep the same image name through every step.
- Use only `SegmentationObject` PNG files from CVAT.
- Do not train without checking that each image has the correct mask.
- Do not overwrite an annotated PNG with a newly enhanced image. The old mask
  may no longer align with it.
- Back up an existing model before training with the same model name.
- Import only the JSON that matches the CVAT image.
- Old prediction files are not deleted automatically. Check file names before
  importing them into CVAT.
- A one-image or one-epoch test checks the workflow only; it does not produce
  a reliable model.

## 10. Common errors

| Error | What to check |
|---|---|
| `No name.tif/name-name.tif image pairs` | Check names such as `1.tif` and `1-1.tif`. |
| `Expected image size` | The image is not `2448 x 1920`; update the size settings or use the correct image. |
| `Trained model not found` | Check the model name and the file inside `models`. |
| `No PNG instance masks found` | Extract the CVAT export under `CVAT/output/label` and use `Segmentation mask 1.1`. |
| `expected exactly one matching image` | Remove duplicate image formats with the same name from the training folder. |
| `labels with disconnected regions` | The CVAT annotation contains a broken instance; correct and export it again. |
| CVAT rejects the JSON | The JSON and uploaded image names do not match. |
| Prediction or training appears slow | CPU processing is slow; wait for completion or use a supported GPU. |

## 11. Training tile overlap

The current training workflow does not use a fixed overlap setting. Cellpose
creates random training crops, so `training/train_cellpose.py` and
`training/train_cellpose_halfscale.py` do not contain a `tile_overlap` value.

The related training setting is the tile size. In
`training/train_cellpose_halfscale.py`, find:

```python
"--tile-size",
"256",
```

Change `256` to the required tile size, for example:

```python
"--tile-size",
"320",
```

This value is read in `training/train_cellpose.py` as:

```python
parser.add_argument("--tile-size", type=int, default=256)
```

It is then passed to Cellpose training as:

```python
bsize=args.tile_size,
```

Normally, change the value in `training/train_cellpose_halfscale.py`. A larger
tile uses more GPU memory. Tile size controls the training crop dimensions; it
does not set a fixed overlap between crops.

`tile_overlap` is a prediction setting, not a `train.train_seg` setting. The
prediction scripts currently use the Cellpose default of `0.1`, which means
10% overlap. To change it, add the required value to the `model.eval` call in
`predict/predict_cellpose.py` or `predict/predict_cellpose_halfscale.py`:

```python
tile_overlap=0.2,
```

In this example, prediction tiles use 20% overlap. Do not add `tile_overlap`
to the `train.train_seg` call because Cellpose training does not accept that
argument.
