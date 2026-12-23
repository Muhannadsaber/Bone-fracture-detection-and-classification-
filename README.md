# Bone Fracture Detection and Classification from X-Rays

Two-stage computer vision pipeline for X-ray fracture analysis: a YOLOv8 detector locates the fracture region, then a Keras CNN classifies the fracture type.

## Detection results

YOLOv8s, 50 epochs, 640 px input, trained on a Tesla T4. Validation on 1,680 images and 2,005 annotated instances:

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| all | 0.916 | 0.857 | 0.896 | 0.666 |
| bone-fractures | 0.901 | 0.756 | 0.820 | 0.477 |
| bones | 0.931 | 0.957 | 0.973 | 0.854 |

Inference speed: 8.6 ms per image (0.3 ms preprocess, 0.8 ms postprocess).

## Fracture-type classification

A Keras CNN over 256x256 crops, 10 output classes: avulsion, comminuted, fracture dislocation, greenstick, hairline, impacted, longitudinal, oblique, pathological, spiral.

Architecture: stacked Conv2D with BatchNormalization, LeakyReLU and Dropout, Adam at 5e-4, categorical cross-entropy, 10 epochs, 90/10 train-validation split, checkpointing on validation loss.

Accuracy for this stage is not recorded in the saved run. Re-run the training and evaluation cells of `fracture_type_classifier.ipynb` to reproduce it.

## Datasets

- Detection: Bone X-rays, Roboflow Universe (workspace `pracainzynierska-pcsrb`), version 7. 8,157 training and 1,680 validation images, two classes.
- Classification: Bone Break Classification, Kaggle, 10 fracture types.

## Files

- `yolov8_fracture_detection.ipynb` training, validation and single-image inference
- `fracture_type_classifier.ipynb` fracture-type CNN

## Running it

1. Open a notebook in Colab with a GPU runtime.
2. `pip install ultralytics roboflow`
3. Replace `YOUR_ROBOFLOW_API_KEY` with your own key and download version 7 of the Bone X-rays dataset.
4. Train: `yolo task=detect mode=train model=yolov8s.pt data=<dataset>/data.yaml epochs=50 imgsz=640`
5. Validate: `yolo task=detect mode=val model=runs/detect/train/weights/best.pt data=<dataset>/data.yaml`

## Notes

- The dataset ships a mix of detection and segmentation labels; the training run used bounding boxes only, and Ultralytics warns about this.
- The two stages are separate notebooks and are not yet wired into one script.

Mohaned Saber Gaber
