# Licenses and third-party material

Our own work in this repository is under the [MIT License](LICENSE), except where listed here.

| Material | Owner and license |
|---|---|
| `ros2/paper_a_detector/` | Our ROS 2 package, under [Apache-2.0](ros2/paper_a_detector/LICENSE) |
| YOLOv10 paper and official code | Wang et al. ([paper](https://arxiv.org/abs/2405.14458), [code](https://github.com/THU-MIG/yolov10), AGPL-3.0). Our training notebook reuses or closely follows parts of this code, which is itself based on Ultralytics |
| `notebooks/01_train_yolov10n_from_scratch.ipynb` | Under [AGPL-3.0](notebooks/LICENSE-AGPL-3.0.txt). We compared it with the official code: the network blocks, label assigner, loss and parts of the detection head contain many identical lines. Data loading, training, checkpointing and evaluation contain few |
| `ros2/yolov10n_onnx/yolov10n.onnx` | Our trained model, exported from that notebook. We treat it as AGPL-3.0 too |
| `bus.jpg` sample photo | [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0. Not in the current files; `spawn_billboard.sh` copies it from the installed package. An early commit in the Git history contains it. It is visible in the pictures in `assets/` and in the demo videos |
| `ultralytics` package | AGPL-3.0. Only `paper_a_detector` uses it, and it is installed separately |
| Photos in the result images, PDFs and notebooks | From COCO, ISR RGB-D, TiROD and UA-DETRAC. They stay under the terms of their owners |

**Older pictures:** `assets/gazebo_detection_demo.png` and `assets/yolov10n_bus_demo.jpg` were added on 17 and 18 December 2026, before our training finished on 21 December. They do not show our trained model. `assets/our_model_gazebo_frame.png` does.

The MIT License does not cover the third-party material above.
