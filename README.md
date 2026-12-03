# Does a larger input recover small clocks?

Sohail, individual five-class semantic segmentation study

## What the notebook investigates

**Sohail-resolution-study.ipynb** trains one small network, a U-Net style decoder on a MobileNetV3-small encoder, to label every pixel as background, person, car, chair or clock. It trains that network at three input sides (96, 160 and 256 pixels) with three seeds each and asks whether a larger input improves the foreground scores, and the clock class above all, since clocks are the smallest objects in the data. The input side is the only thing that differs between the arms. All scores are counted on the pixels of the original photographs.

## Data placement

Two files are needed and neither is changed by the notebook.

1. `RMDS_segmentation_dataset_semA_2026.zip`, the assignment archive with 700 images and `annotations.json`. An extracted copy of it works as well.
2. `Gemini-scenes.zip`, which is in this folder and holds the ten generated scenes. The prompts that produced them are in `gemini/request.txt` and a note on how they were made is in `gemini/provenance.txt`.

## Running on Colab

1. Open the notebook in Colab and choose a GPU runtime (Runtime, Change runtime type, T4 GPU).
2. Upload both zip files to the session storage, which is the `/content` folder shown in the file panel. If one is missing, the first cell asks for it with an upload button.
3. Choose Runtime, Run all. The cells must run in order from the top.
4. The last cell zips the evidence folder and starts the download. Download it before the session goes idle, because session storage is not kept.

The first cell has a switch, `FRESH_START`. It is `True` by default, which deletes everything a previous run wrote in the working folder, so every run produces new outputs. Set it to `False` only to continue after a disconnect. Finished trainings are then reused when their saved settings fingerprint equals the current one, and their full epoch log is printed again.

The timing cell prints a projection before training starts, measured on the machine in use. The saved run used an NVIDIA L4 GPU, as the environment cell printed, not a T4. On it the pilot measured 0.054, 0.061 and 0.104 seconds per update at 96, 160 and 256 px and projected 49 minutes for the nine runs. The epoch times printed in the training log add up to 783.5 seconds at 96 px, 860.4 at 160 px and 1257.3 at 256 px, 2901.2 seconds in all, which divided by 60 is about 48.4 minutes of training. A T4 is slower than an L4, so the same Run all will take longer on a T4; read the projection the timing cell prints and lower `epochs` in `CFG` if it is well above the time you have. The notebook also runs on a CPU, only slowly.

## Run order

The notebook first writes six modules to disk and then calls them from short cells.

| Step | Cells | What happens |
| --- | --- | --- |
| 1 | settings | settings, clean start, locate the data |
| 2 | module cells | write `clock_model.py`, `study.py`, `audit.py`, `analyse.py`, `reference.py`, `unseen.py` |
| 3 | environment | save settings and package versions, check the metric code on a hand-worked example |
| 4 | data | rasterise masks, screen for duplicates, split by image, print the split table |
| 5 | data checks | image sizes, class balance, clock size at each input side, image and mask pairs |
| 6 | timing | time a few updates per side and print the projected total |
| 7 | training | nine runs, one log line per epoch |
| 8 | selection | choose the input side and the model on validation only |
| 9 | test | score every run on the test images, tables, confusion matrix, paired bootstrap, clock crops |
| 10 | reference | pretrained DeepLabV3 on the same test images |
| 11 | facts | print the numbers the discussion uses |
| 12 | scenes | predictions for the generated scenes |
| 13 | inference and packaging | segment one image, zip the evidence |

The modules in this folder are the same text as the module cells. The notebook overwrites them when it runs.

## Output files

Everything is written under `evidence/` in the working folder.

| File | Content |
| --- | --- |
| `config.json`, `environment.json` | settings with their fingerprint, package versions, device and GPU name |
| `index.json` | one record per image: size, pixels per class, clock instance areas |
| `duplicate_pairs.json`, `split.json`, `split_table.csv` | duplicate screen result, image ids per split, class table per split |
| `eda-*.png`, `eda_clock_scale.csv` | data check figures and the clock size table |
| `timing_pilot.csv` | seconds per update and projected minutes per side |
| `runs/side*-seed*/history.json` | per-epoch log of one run with its settings and crop plan fingerprints |
| `runs/side*-seed*/val_confusions.npy`, `test_confusions.npy` | one 5 x 5 pixel confusion matrix per image, truth in rows, at original resolution |
| `validation_runs.csv`, `selection.json` | validation score of every run and the selected side and seed |
| `selected-model.pt` | checkpoint of the selected model |
| `test_per_class.csv`, `test_runs.csv`, `test_by_side.csv` | test scores per class and run, headline scores per run, seed mean and SD per side |
| `selected_test_confusion.npy`, `test-confusion.png` | summed test confusion matrix of the selected model |
| `bootstrap_high_minus_low.csv` | paired bootstrap interval, largest side minus smallest side |
| `clock_size_bands.csv`, `clock-size-bands.png`, `clock-crops.png` | clock results by clock size and zoomed predictions |
| `comparator.json`, `comparator_test_confusions.npy`, `comparator_per_class.csv` | pretrained reference: label mapping, confusions, scores |
| `test_image_gaps.csv`, `test_clock_images.csv` | per-image change between the two sides, clock IoU per clock image |
| `clock_fit_on_training_images.csv` | clock IoU of every run on the training images that contain a clock |
| `training-curves.png`, `test-class-iou.png` | training curves and test IoU per class |
| `gemini/*-labels.png`, `gemini/*-overlay.png`, `gemini/predicted-class-shares.csv` | predictions for each generated scene |
| `inference/` | output of the single-image example |

Label maps are PNG files with the integers 0 background, 1 person, 2 car, 3 chair and 4 clock. Scores that do not exist, such as the IoU of a class with no true pixels, are printed as n/a and stored as empty cells.

## Inference on a new image

After the notebook has run, set `MY_IMAGE` in the cell under "Segment any image" to the name of an uploaded file and run that cell. The same call works in any later cell or script in the working folder:

```python
from pathlib import Path
from unseen import segment

labels = segment("my_photo.jpg", Path("evidence/selected-model.pt"), Path("evidence/inference"))
```

`labels` is an array with the height and width of the photograph. The function also saves `my_photo-labels.png` and `my_photo-overlay.png`, the overlay with a colour key.

## Requirements

`requirements.txt` lists the packages the code imports, with lower bounds that a current Colab runtime already meets. The exact versions of a run are recorded in `evidence/environment.json`. Seeds fix the split, the starting weights and the crop plan. Some GPU operations are not bit-for-bit repeatable, so a repeat run can differ in the last decimals.
