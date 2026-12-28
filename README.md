# YOLOv10-N from Scratch

**Deep Learning final project · CSE 433, Emerging Topics in Computer Science and Engineering**<br>
Egypt-Japan University of Science and Technology (E-JUST)<br>
Instructor: Prof. Walid Gomaa · Teaching assistant: Eng. Esraa Metwally

[![License: MIT and AGPL-3.0](https://img.shields.io/badge/License-MIT%20%2B%20AGPL--3.0-blue.svg)](NOTICE.md) [![Paper: arXiv 2405.14458](https://img.shields.io/badge/Paper-arXiv%202405.14458-b31b1b.svg)](https://arxiv.org/abs/2405.14458) ![Framework: PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-ee4c2c.svg) ![Export: ONNX](https://img.shields.io/badge/Export-ONNX-005ced.svg) ![Robot: ROS 2](https://img.shields.io/badge/Robot-ROS%202-22314e.svg)

This project covers the full path of a modern object detector: we built YOLOv10-N in PyTorch, trained it from random weights on part of COCO, tested it on three more datasets, exported it to ONNX, and ran it on a simulated TurtleBot3 robot in ROS 2 and Gazebo.

YOLOv10 finds objects **without NMS**, the usual step that removes duplicate boxes. The network's output is already the final list of objects.

## Team

This is a team project.

| Name | University ID |
|---|---|
| Hassan Abouelgoud | 120230083 |
| Ahmed Rashed | 120230263 |
| Mairoun Meachel | 120230136 |

**Documents:** [Report (PDF)](report/Report.pdf) · [Slides (PDF)](slides/YOLOv10_Presentation.pdf) · [Slides (PPTX)](slides/YOLOv10_Presentation.pptx) · [Paper](https://arxiv.org/abs/2405.14458)

## Key results

| | |
|---|---|
| Accuracy on our COCO test split | **24.7% mAP@50:95**, 36.7% mAP@50 |
| Model size after export | 2.31M parameters, 8.9 MiB ONNX file |
| Speed on a Tesla T4 (PyTorch FP16, not TensorRT) | 10.1 ms per image, end to end |
| Speed in ROS 2 on a laptop CPU, with Gazebo running | about 4 FPS |
| Training | 100 epochs, 25.6 hours, 8 Kaggle sessions |

![Our trained model on the Gazebo camera image](assets/our_model_gazebo_frame.png)

*Our trained model on the robot's camera image. Frame from the [driving video](results/Video/yolov10n_ros2_turtlebot3_driving_boxes.mp4).*

## Contents

- [How it works](#how-it-works)
- [Folder structure](#folder-structure)
- [Training](#training)
  - [Training schedule: only 100 epochs](#training-schedule-only-100-epochs)
- [Results](#results)
- [ROS 2 demo](#ros-2-demo)
- [How to run](#how-to-run)
- [Troubleshooting](#troubleshooting)
- [Limitations and what we did not verify](#limitations-and-what-we-did-not-verify)
- [License and credits](#license-and-credits)

## How it works

YOLOv10 trains with two heads:

- **One-to-many head:** each object is matched to several predictions. This helps training. It is removed after training.
- **One-to-one head:** each object is matched to one prediction. This is the only head used at run time, so there are no duplicates to remove.

Our ONNX model returns 300 rows of `x1, y1, x2, y2, score, class`. The ROS 2 node only applies a score threshold. The ONNX graph has no `NonMaxSuppression` operator.

![Architecture](report/figures/fig_architecture.png)

The training notebook does not import the `ultralytics` library. Its network blocks, label assigner and loss reuse or closely follow the [official YOLOv10 code](https://github.com/THU-MIG/yolov10).

## Folder structure

```
├── notebooks/     01 training, 02 TiROD and UA-DETRAC test, 03 ISR test
├── results/       training run, ISR results, TiROD and UA-DETRAC report, videos
├── ros2/
│   ├── yolov10n_onnx/       our trained model and its ROS 2 node (used in the videos)
│   ├── paper_a_detector/    ROS 2 package for .pt weights, with a launch file
│   ├── sim_assets/          bus picture for the Gazebo world
│   └── run_all.sh           builds and tests paper_a_detector
├── report/        final report (Markdown and PDF) and its figures
├── slides/        presentation (PPTX and PDF)
├── docs/          original project proposal
└── assets/        demo pictures (two are older, see NOTICE.md)
```

[results/README.md](results/README.md) explains each result file.

## Training

| Setting | Value |
|---|---|
| Model | YOLOv10-N, 80 COCO classes, no pretrained weights |
| Data | 30,000 COCO 2017 images: 27,000 training, 1,500 validation, 1,500 test |
| Epochs | **100** (the paper uses 500). The best epoch was the last one |
| Input size, batch size | 640 x 640, 64 |
| Optimizer | SGD, learning rate 0.01 falling in a straight line to about 0.0002 in the last epoch, momentum 0.937, weight decay 0.0005 |
| Augmentation | Mosaic (off for the last 10 epochs), scaling, translation, horizontal flip, HSV colour changes |
| Hardware and time | Kaggle, 2x Tesla T4, 25.6 hours of training over 8 sessions |

![Training curves](report/figures/fig_training_curves.png)

### Training schedule: only 100 epochs

We trained for only 100 epochs because our Kaggle GPU time was limited. Kaggle also stops long sessions, so we split the run into 8 sessions. Each session continued from the last saved checkpoint.

| Session | Epochs | Training hours | Validation mAP@50:95 at the end |
|---|---|---|---|
| 1 | 1–8 | 1.95 | 7.1% |
| 2 | 9–28 | 5.11 | 19.0% |
| 3 | 29–34 | 1.52 | 20.6% |
| 4 | 35–52 | 5.17 | 22.5% |
| 5 | 53–65 | 3.25 | 23.4% |
| 6 | 66–82 | 4.17 | 24.2% |
| 7 | 83–99 | 4.23 | 25.4% |
| 8 | 100 | 0.23 | 25.5% |
| **Total** | **100** | **25.6** | |

| Phase | Epochs | What changes |
|---|---|---|
| Warm-up | 1–3 | The learning rate is raised step by step |
| Main training | 4–90 | Mosaic augmentation is on |
| Final phase | 91–100 | Mosaic is off, so the model sees normal images |

Accuracy was still rising slowly at epoch 100, so longer training would probably help. At the same speed, the paper's 500 epochs would take about 128 hours (our estimate, 5 x 25.6). The numbers for every epoch are in [training_history.csv](results/training_run/yolov10n_run/weights/training_history.csv).

## Results

### Accuracy on COCO

| Metric | Validation | Test |
|---|---|---|
| mAP@50:95 | 25.5% | **24.7%** |
| mAP@50 | 37.3% | **36.7%** |
| mAP@75 | 27.0% | 26.5% |
| AP small / medium / large | 12.6 / 28.3 / 35.0% | 11.5 / 27.2 / 36.2% |
| Precision / recall (score 0.25, IoU 0.5) | 73.6 / 31.6% | 72.6 / 32.0% |

When the model reports an object, it is usually right. At this threshold it misses about two thirds of the objects. Small objects are the hardest.

### Compared with the paper

| | Paper (YOLOv10-N) | Ours |
|---|---|---|
| mAP@50:95 | 38.5% | 24.7% |
| Training images | about 118,000 | 27,000 |
| Epochs | 500 | 100 |
| Tested on | COCO val2017 (5,000 images) | our own split (1,500 images) |

We expected a lower score with fewer images and epochs. The test images are different, so this is not an exact comparison.

### Other datasets, with damaged images (mAP@50)

The model was not trained on these datasets. Only classes shared with COCO are counted.

| Condition | ISR (2,500 images) | UA-DETRAC (100) | TiROD (100) |
|---|---|---|---|
| Original | 71.1% | 77.7% | 26.6% |
| Low light | 62.5% | 63.3% | 19.7% |
| Motion blur | 43.3% | 63.7% | 4.8% |
| Gaussian noise | 20.2% | 52.1% | 13.9% |
| JPEG compression | 43.7% | 68.5% | 19.0% |
| Gaussian blur | 66.0% | 74.7% | 21.5% |

Noise hurts most on ISR and UA-DETRAC. Motion blur hurts most on TiROD, the dataset closest to a small robot's view. The 100-image results are only a quick test.

## ROS 2 demo

```
Gazebo camera --> /camera/image_raw --> yolov10_ros2_node.py --> /detections        (Detection2DArray)
                                                             --> /detections_image  (image with boxes)
```

The default TurtleBot3 world has no COCO objects, so we put a picture of a bus and people in front of the robot.

| Test | Result | Video |
|---|---|---|
| Default world, 50 frames | Nothing detected, as expected | [test video](results/Video/yolov10n_ros2_turtlebot3_test.mp4) |
| Picture added, robot still, 100 frames | Person (mean score 0.69) and bus (0.64) in all frames | same video |
| Robot drives about 1 m to the picture and back, 159 frames | Person in 159, bus in 57, a wrong "train" in 6 | [driving video](results/Video/yolov10n_ros2_turtlebot3_driving_boxes.mp4) |

## How to run

The team tested this on ROS 2 Lyrical with Python 3.14. You also need `turtlebot3_gazebo`, `cv_bridge`, `vision_msgs`, `ros_gz_sim` and `rqt_image_view`. Run all commands from the root of this repository.

**1. Set up Python (once)**

```bash
python3 -m venv --system-site-packages ~/yolo_onnx_env
~/yolo_onnx_env/bin/pip install -r requirements.txt
```

**2. Start the simulation**

```bash
source /opt/ros/lyrical/setup.bash
export TURTLEBOT3_MODEL=waffle_pi
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
```

**3. Start the detector (second terminal)**

```bash
source /opt/ros/lyrical/setup.bash
~/yolo_onnx_env/bin/python ros2/yolov10n_onnx/yolov10_ros2_node.py --ros-args \
  -p publish_image:=true -p use_sim_time:=true
```

| Parameter | Default | Meaning |
|---|---|---|
| `image_topic` | `/camera/image_raw` | Camera topic to read |
| `conf_threshold` | `0.25` | Lowest score to report |
| `publish_image` | `false` | Also publish the image with boxes |
| `use_gpu` | `false` | Use CUDA (needs `onnxruntime-gpu`) |
| `model_path`, `labels_path` | files next to the node | Use another model |

**4. Add the bus picture and view the result (third terminal)**

The picture comes from the `ultralytics` package, so first set up `~/yolo_env` as described in the [paper_a_detector README](ros2/paper_a_detector/README.md).

```bash
source /opt/ros/lyrical/setup.bash
bash ros2/sim_assets/spawn_billboard.sh
ros2 run rqt_image_view rqt_image_view /detections_image
```

**Notebooks.** They were made for Kaggle with GPUs.

| Notebook | What it does |
|---|---|
| [01_train_yolov10n_from_scratch](notebooks/01_train_yolov10n_from_scratch.ipynb) | Model, training, COCO test and ONNX export |
| [02_evaluate_tirod_detrac](notebooks/02_evaluate_tirod_detrac.ipynb) ([with outputs](notebooks/02_evaluate_tirod_detrac_executed.ipynb)) | TiROD and UA-DETRAC test |
| [03_evaluate_isr](notebooks/03_evaluate_isr.ipynb) | ISR test. Saved without outputs; the results are in [results/isr](results/isr/) |

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'onnxruntime'` | Start the node with `~/yolo_onnx_env/bin/python`, not `python3` |
| `KeyError: 16` from `cv_bridge` | Run `pip uninstall opencv-python` in that environment, so the system OpenCV is used |
| No detections in the default world | This is expected. Add the bus picture |
| The camera topic sends no images | Press play in Gazebo |
| Jumping clock or mixed images | Two simulations are running. Close one |

## Limitations and what we did not verify

- Accuracy is well below the paper's. We used only 100 epochs and about 23% of the images.
- We did not repeat the paper's ablation tests. The ones in the report are the paper's own numbers.
- TiROD and UA-DETRAC were tested on only 100 images each.
- We did not check how the ISR images were split, or whether any of them are also in COCO.
- We did not use TensorRT and did not run on a real Jetson, so our speed cannot be compared with the paper's 1.84 ms.
- The ROS 2 demo uses one flat picture in one world. It shows that the pipeline works, not how accurate the model is in general.
- The ROS 2 numbers can be read on screen in the two videos. There are no separate log files for them.
- The `.pt` weights are not in the current files; a copy is inside a zip file in the older Git history. The trained ONNX model is in [ros2/yolov10n_onnx](ros2/yolov10n_onnx/).

## License and credits

| Part | License |
|---|---|
| Our own files, unless listed below | [MIT](LICENSE) |
| Training notebook and the model exported from it | [AGPL-3.0](notebooks/LICENSE-AGPL-3.0.txt), because the notebook reuses official YOLOv10 code |
| `ros2/paper_a_detector` | [Apache-2.0](ros2/paper_a_detector/LICENSE) |

[NOTICE.md](NOTICE.md) has the details and the third-party material.

- **YOLOv10** is by Ao Wang et al., Tsinghua University: [paper](https://arxiv.org/abs/2405.14458), [official code](https://github.com/THU-MIG/yolov10)
- **Data:** [COCO](https://cocodataset.org), ISR RGB-D, TiROD and UA-DETRAC
- **Bus picture:** the `bus.jpg` sample from [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0

To cite this project, see [CITATION.cff](CITATION.cff). To change something, see [CONTRIBUTING.md](CONTRIBUTING.md). The original plan is in [docs/Proposal.md](docs/Proposal.md). It was first written for CSE 429 and then updated for CSE 433. Not everything in it was done.
