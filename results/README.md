# Results

Every number in the main README comes from the files here, except the ROS 2 numbers (see the last section).

## training_run/: training and the COCO test

| File | What it is |
|---|---|
| [`yolov10n_run/final_test_report.json`](training_run/yolov10n_run/final_test_report.json) | **Test result** on 1,500 images: AP, precision, recall, speed |
| [`yolov10n_run/val_vs_test.csv`](training_run/yolov10n_run/val_vs_test.csv) | Validation and test side by side |
| [`yolov10n_run/final_report.json`](training_run/yolov10n_run/final_report.json) | Settings, software versions, validation and test results together |
| [`yolov10n_run/best_epoch_record.json`](training_run/yolov10n_run/best_epoch_record.json), [`best_validation_report.json`](training_run/yolov10n_run/best_validation_report.json) | The best epoch (epoch 100) |
| [`yolov10n_run/config.json`](training_run/yolov10n_run/config.json) | Settings of the last Kaggle session |
| [`yolov10n_run/weights/training_history.csv`](training_run/yolov10n_run/weights/training_history.csv) ([`.xlsx`](training_run/yolov10n_run/weights/training_history.xlsx)) | Losses, AP, speed and time for each epoch |
| [`yolov10n_run/weights/per_class_ap_history.csv`](training_run/yolov10n_run/weights/per_class_ap_history.csv) | AP of each class for each epoch |
| [`yolov10n_run/weights/checkpoint_manifest.json`](training_run/yolov10n_run/weights/checkpoint_manifest.json) | SHA-256 of the `.pt` checkpoints. The checkpoints themselves are not here |
| [`curves_and_reports/training_curves.png`](training_run/curves_and_reports/training_curves.png) | Training curves |
| [`curves_and_reports/test_predictions.png`](training_run/curves_and_reports/test_predictions.png) | Example detections |
| [`curves_and_reports/test_per_class_ap.csv`](training_run/curves_and_reports/test_per_class_ap.csv) | Test AP of each of the 80 classes |
| [`curves_and_reports/training_config.json`](training_run/curves_and_reports/training_config.json) | Training settings |
| [`curves_and_reports/training_report.pdf`](training_run/curves_and_reports/training_report.pdf) | Full training report, 74 pages |
| [`curves_and_reports/yolov10n_summary_report.pdf`](training_run/curves_and_reports/yolov10n_summary_report.pdf) | Short training report, 16 pages |
| [`coco_split.json`](training_run/coco_split.json) | Image IDs of the 27,000 / 1,500 / 1,500 split |
| [`coco_gt_val.json`](training_run/coco_gt_val.json), [`coco_gt_test.json`](training_run/coco_gt_test.json) | Labels of the validation and test images |
| [`resource_log.csv`](training_run/resource_log.csv) | Memory and CPU use in the last session |
| [`notebook_figures/`](training_run/notebook_figures/) | Pictures saved from the training notebook |

## isr/: ISR RGB-D test, 2,500 images

| File | What it is |
|---|---|
| [`ISR_summary.csv`](isr/ISR_summary.csv), [`combined_summary.csv`](isr/combined_summary.csv) | **All six conditions in one table** (both files have the same content) |
| [`experiment_report.json`](isr/experiment_report.json), [`config.json`](isr/config.json) | Full report and settings |
| `original/`, `low_light/`, `motion_blur/`, `gaussian_noise/`, `jpeg_compression/`, `gaussian_blur/` | For each condition: metrics, AP per class, time per image, a sample picture |
| [`fp32_fp16_verification.csv`](isr/fp32_fp16_verification.csv) | FP32 against FP16 on 20 images |
| [`memory_summary.csv`](isr/memory_summary.csv), [`memory_log.csv`](isr/memory_log.csv) | Memory use |
| [`dataset_audit.json`](isr/dataset_audit.json), [`dataset_eda.json`](isr/dataset_eda.json), [`class_mapping.csv`](isr/class_mapping.csv) | Data checks and class matching with COCO |
| [`ground_truth.json`](isr/ground_truth.json), [`coco_ground_truth.json`](isr/coco_ground_truth.json) | Labels |
| `*.png` | Charts and sample pictures |
| [`ISR_FINAL_RESULTS.zip`](isr/ISR_FINAL_RESULTS.zip) | The original package. It also has the raw `predictions.json` files, which are too large to unpack here |

**Note:** ISR precision and recall use IoU **0.7**. The COCO test uses IoU 0.5, so do not compare them directly. mAP is not affected.

## TiROD and UA-DETRAC

[`tirod_detrac_report.pdf`](tirod_detrac_report.pdf): quick test with 100 images per dataset. Not a final result.

## Video/: ROS 2 recordings

- [`yolov10n_ros2_turtlebot3_test.mp4`](Video/yolov10n_ros2_turtlebot3_test.mp4): default world, then the bus picture with the robot standing still
- [`yolov10n_ros2_turtlebot3_driving_boxes.mp4`](Video/yolov10n_ros2_turtlebot3_driving_boxes.mp4): the robot drives to the picture and back

The ROS 2 numbers (about 4 FPS, frame counts, scores) were written down during these tests. There is no raw log file for them in this repository.
