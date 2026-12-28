---
title: "YOLOv10-N from Scratch: NMS-Free Real-Time Object Detection, Trained, Evaluated and Deployed on a ROS 2 Robot"
subtitle: "Deep Learning — Final Project Report"
---

**Course:** CSE 433, Emerging Topics in Computer Science and Engineering, Egypt-Japan University of Science and Technology (E-JUST)\
**Instructor:** Prof. Walid Gomaa · **Teaching assistant:** Eng. Esraa Metwally\
**Team:** Hassan Abouelgoud (120230083), Ahmed Rashed (120230263), Mairoun Meachel (120230136)\
**Paper:** A. Wang et al., *YOLOv10: Real-Time End-to-End Object Detection*, NeurIPS 2024 ([arXiv 2405.14458](https://arxiv.org/abs/2405.14458))\
**Code and results:** [github.com/Hassan-Abouelgoud/YOLOv10-DL-Final-Project](https://github.com/Hassan-Abouelgoud/YOLOv10-DL-Final-Project) (`notebooks/`, `results/`, `ros2/`)

## 1. Summary

YOLOv10 is a family of object detectors that removes the **non-maximum suppression (NMS)** post-processing step, so the network's output is already the final list of objects. We re-implemented the smallest model, **YOLOv10-N**, in plain PyTorch (no `ultralytics` library), trained it **from scratch** on 30,000 COCO images, exported it to ONNX, and ran it as the vision module of a simulated TurtleBot3 in ROS 2 and Gazebo.

| | Result |
|---|---|
| Accuracy on our COCO test split (1,500 images) | **24.7 % mAP@50:95**, 36.7 % mAP@50 |
| Model size | 2.31 M parameters, about 6.8 GFLOPs, 8.9 MiB ONNX file |
| Speed, Tesla T4, PyTorch FP16, batch 1 | 10.1 ms per image end to end (8.3 ms network only) |
| Speed, ROS 2 node on a laptop CPU with Gazebo running | about 4 FPS |
| Training cost | 100 epochs, 25.6 hours on 2× Tesla T4, 8 Kaggle sessions |

The paper reports 38.5 % AP for the same model. Our lower number is expected: we used about a quarter of the images and a fifth of the epochs (Section 5.3). All our own results come from files stored in this repository; Section 8 lists what we did **not** verify.

## 2. Background: what YOLOv10 changes

Earlier YOLO models train with a **one-to-many** label assignment: each ground-truth object is matched to several nearby predictions, which gives rich training signal. The price is that, at test time, the network outputs many overlapping boxes for one object, so NMS must remove duplicates. NMS is slow, has hyper-parameters (the IoU threshold) that change the result, and is awkward to put inside an exported model.

YOLOv10 attacks this from two sides.

**NMS-free training with consistent dual assignments.** The network has two heads. The *one-to-many* head is used only for training and gives the rich supervision. The *one-to-one* head matches each object to exactly one prediction, so its output needs no NMS; it is the only head used at inference. Both heads rank candidate predictions with the same score

<p style="text-align:center;font-size:11pt;margin:6px 0"><i>m</i>(α, β) = <i>s</i> · <i>p</i><sup>α</sup> · IoU(<i>b̂</i>, <i>b</i>)<sup>β</sup></p>

where <i>s</i> is a spatial prior (is the anchor inside the object), <i>p</i> the predicted class probability and IoU the overlap between predicted box <i>b̂</i> and true box <i>b</i>. The paper requires the one-to-one settings to follow the one-to-many ones, α<sub>o2o</sub> = <i>r</i>·α<sub>o2m</sub> and β<sub>o2o</sub> = <i>r</i>·β<sub>o2m</sub> (default <i>r</i> = 1). With this *consistency*, the best one-to-many match is also the best one-to-one match, so the two heads pull the shared features in the same direction.

**Holistic efficiency–accuracy design.** The paper reviews each part of YOLO and changes the parts that waste computation or limit accuracy:

* a **lightweight classification head** (depthwise-separable convolutions), because the paper reports that the classification branch has less influence on accuracy than the box branch;
* **spatial-channel decoupled downsampling (SCDown)**: a 1×1 convolution changes the channels, then a 3×3 depthwise convolution halves the resolution, instead of one expensive 3×3 stride-2 convolution;
* **rank-guided block design**: stages whose layers are most redundant (lowest intrinsic rank) are switched to the compact inverted block (CIB);
* **large-kernel convolution** (7×7 depthwise in deep stages, small models only) and **partial self-attention (PSA)**, which runs attention on half of the channels of the last stage only, to enlarge the receptive field cheaply.

The paper's YOLOv10-N has 2.3 M parameters, 6.7 GFLOPs, 38.5 % AP on COCO val2017 and 1.84 ms latency on a T4 GPU with TensorRT.

## 3. Network architecture (our implementation)

Our implementation (`notebooks/01_train_yolov10n_from_scratch.ipynb`, 26 code cells) is a single PyTorch notebook that follows the paper and the official code (THU-MIG/yolov10, AGPL-3.0). It does not import the `ultralytics` library, but several parts, mainly the network blocks, the label assigner and the loss, reuse or closely follow the official code. The data pipeline, training engine, checkpointing and evaluation are largely our own code. It uses the same layer names as the official model so that official weights could be loaded for checking. Figure 1 shows the data flow.

![Figure 1. YOLOv10-N as implemented. Green blocks are YOLOv10 changes.](figures/fig_architecture.png)

**Building blocks.**

| Block | What it does |
|---|---|
| `Conv` | convolution, batch norm, SiLU |
| `C2f` | split the channels, pass one part through several bottlenecks, concatenate all intermediate outputs (YOLOv8 style) |
| `SPPF` | three chained 5×5 max-pools concatenated, to mix context at several sizes |
| `SCDown` | 1×1 point-wise then 3×3 depthwise stride-2 convolution |
| `RepVGGDW` | 7×7 depthwise plus 3×3 depthwise branch, fused into one kernel after training |
| `CIB` / `C2fCIB` | compact inverted block: depthwise, point-wise expand, large-kernel depthwise, point-wise project |
| `PSA` | half of the channels go through multi-head self-attention and a feed-forward layer, then are concatenated back |
| `DFL` | decodes each box side from a 16-bin probability distribution |

**Backbone and neck.** The backbone downsamples the image by 8, 16 and 32 with `SCDown` in place of strided convolutions, and ends with `SPPF` and `PSA`. A path-aggregation neck passes information top-down and bottom-up and returns three feature maps (80×80, 40×40, 20×20 for a 640×640 input), which gives 8,400 anchor points.

**Dual head.** Each head has a *box branch* (two 3×3 convolutions and a 1×1 convolution producing 4×16 distribution values) and a *lightweight class branch* (two [depthwise 3×3, point-wise 1×1] pairs and a 1×1 convolution producing 80 scores). The one-to-one head receives its input features through `.detach()`: its gradients stop at the head, so the backbone and neck learn only from the one-to-many branch, while the one-to-one head learns to pick one box per object from those features.

**Inference path.** Boxes are decoded for all 8,400 anchors, the 300 best (score) are kept by a plain Top-K, and the result has the fixed shape `[300, 6]` (x1, y1, x2, y2, score, class). No NMS appears anywhere.

**Self-checks (notebook cell 15, run before training).** (1) The head outputs have the right shapes; (2) the loss is connected to every output; (3) a loss on the one-to-one head alone gives **no** gradient to the backbone, while the one-to-many loss does; (4) in deploy mode the one-to-many head is removed and the output is 300 boxes without NMS; (5) the model size matches the paper:

| | Parameters | GFLOPs |
|---|---|---|
| Ours, training (both heads) | 2.78 M | – |
| Ours, deploy (one-to-one only, fused) | **2.31 M** | **6.8** |
| Paper, Table 1 (YOLOv10-N) | 2.3 M | 6.7 |

The small FLOPs difference may come from different counting methods; we did not check this.

## 4. Training and loss

### 4.1 Data and setup

| Setting | Value |
|---|---|
| Data | 30,000 randomly chosen COCO 2017 images, split 90 / 5 / 5 % → **27,000 train, 1,500 validation, 1,500 test** (seed 0, split saved in `coco_split.json`) |
| Model | YOLOv10-N, 80 classes, random initialisation (no pretrained weights) |
| Input | letterbox to 640×640, padding value 114 |
| Epochs, batch | 100, nominal batch 64 (gradient accumulation when the real batch is smaller) |
| Hardware | Kaggle, 2× Tesla T4 (FP16 mixed precision), peak 9.3 GB GPU memory, up to about 32 images/s |
| Time | 8 sessions, 25.6 hours of training (about 15 minutes per epoch), plus 1.8 hours of validation (about 1 minute per epoch) |

The Kaggle session limit forced us to stop and resume. The notebook therefore saves each checkpoint atomically, verifies it, keeps the previous one, records a SHA-256 manifest and copies it to a Kaggle dataset; training resumed from epoch 52 in session 5 without losing state.

**Training schedule.** We trained for **only 100 epochs**, against 500 in the paper, because our Kaggle GPU time was limited. At the same speed, 500 epochs would need about 128 hours of training (an estimate, 5 × 25.6). The 100 epochs were split over 8 sessions:

| Session | Epochs | Training hours | Validation mAP@50:95 at the end |
|---|---|---|---|
| 1 | 1–8 | 1.95 | 7.1 % |
| 2 | 9–28 | 5.11 | 19.0 % |
| 3 | 29–34 | 1.52 | 20.6 % |
| 4 | 35–52 | 5.17 | 22.5 % |
| 5 | 53–65 | 3.25 | 23.4 % |
| 6 | 66–82 | 4.17 | 24.2 % |
| 7 | 83–99 | 4.23 | 25.4 % |
| 8 | 100 | 0.23 | 25.5 % |
| **Total** | **100** | **25.6** | |

### 4.2 Label assignment

For each ground-truth box the assigner (a task-aligned assigner) works in five steps: keep anchors whose centre lies inside the box, compute <i>m</i> = <i>s</i>·<i>p</i><sup>α</sup>·IoU<sup>β</sup> for them, choose the top-<i>k</i> anchors by <i>m</i>, resolve anchors claimed by two objects by highest IoU, and build the targets with the alignment metric normalised per object. We use α = 0.5 and β = 6 for **both** heads (<i>r</i> = 1, consistent), and <i>k</i> = 10 for the one-to-many head and <i>k</i> = 1 for the one-to-one head. This is the only difference between the two branches.

### 4.3 Loss

Each branch has three terms:

<p style="text-align:center;font-size:10.5pt;margin:6px 0"><i>L</i><sub>branch</sub> = λ<sub>cls</sub>·BCE + λ<sub>box</sub>·CIoU + λ<sub>dfl</sub>·DFL,&nbsp;&nbsp; λ<sub>cls</sub> = 0.5, λ<sub>box</sub> = 7.5, λ<sub>dfl</sub> = 1.5</p>

* **BCE** is a binary cross-entropy on the class scores, with the alignment metric as the soft target for positive anchors.
* **CIoU** is the box loss: it penalises low overlap, centre distance and aspect-ratio mismatch.
* **DFL** (distribution focal loss) trains the 16-bin distribution of every box side to concentrate around the true value.

The total loss is <i>L</i> = <i>L</i><sub>o2m</sub> + <i>L</i><sub>o2o</sub>, multiplied by the batch size. At epoch 100 the individual terms are:

| | box | class | DFL |
|---|---|---|---|
| one-to-many | 1.20 | 1.33 | 1.30 |
| one-to-one | 1.44 | 1.73 | 1.29 |

The one-to-one head has the larger class loss, which is expected: it must commit to one box per object and is penalised for every duplicate.

### 4.4 Optimiser, schedule and augmentation

* **SGD** with momentum 0.937 (Nesterov), three parameter groups: biases and batch-norm weights without weight decay, convolution weights with weight decay 5×10<sup>−4</sup>.
* **Learning rate** 0.01 decaying linearly to 0.0001; **3 warm-up epochs** with momentum 0.8 and bias learning rate 0.1.
* **EMA** of the weights (decay up to 0.9999), gradient clipping at norm 10, mixed precision. A batch with NaN or Inf loss is skipped instead of crashing the run.
* **Augmentation:** mosaic (four images in one) for epochs 1–90 and switched off for the last 10 epochs, random scale 0.5, translation 0.1, horizontal flip 0.5, HSV colour jitter (0.015, 0.7, 0.4). No mix-up or copy-paste.
* **Model selection:** best epoch by validation mAP@50:95 (ties by AP50, AP75, then latency). The best epoch was the last, epoch 100.

![Figure 2. Training and validation loss (left) and validation AP (right).](figures/fig_training_curves.png)

Figure 2 shows that the validation loss is still falling slowly and that mAP was still rising at epoch 100 (+0.4 points over the last 5 epochs), so the model is **under-trained, not over-fitted**. Training loss (8.30) is below validation loss (9.24) by a modest margin only.

## 5. Results

### 5.1 Accuracy

All values are on COCO-style metrics (mAP over IoU 0.50:0.95 unless stated). Precision and recall use confidence ≥ 0.25 and IoU ≥ 0.5.

| Metric | Validation (1,500) | Test (1,500) |
|---|---|---|
| mAP@50:95 | 25.5 % | **24.7 %** |
| mAP@50 | 37.3 % | **36.7 %** |
| mAP@75 | 27.0 % | 26.5 % |
| AP small / medium / large | 12.6 / 28.3 / 35.0 % | 11.5 / 27.2 / 36.2 % |
| Precision / recall | 73.6 / 31.6 % | 72.6 / 32.0 % |

Validation and test mAP agree within one point (AP by object size differs by up to 1.3 points), so the validation score is a fair estimate and there is no sign that the best-epoch choice over-fitted the validation images. Precision is high and recall low: at confidence 0.25 the model is right when it reports an object, but misses about two thirds of the labelled objects (many are small or scored below 0.25). The average precision metric does not use that threshold.

**Per class (test split, AP@50:95, 80 classes, median 22.7 %).** Best: giraffe 64.2, elephant 61.5, zebra 60.1, stop sign 54.3, toilet 53.1. Worst: hair drier 0.0, toothbrush 1.1, handbag 2.3, spoon 3.9, knife 4.0. Large objects with a distinctive look work best; small household items worst. This is also the pattern of the AP by size above.

![Figure 3. Example detections on test images.](figures/fig_test_predictions.jpg)

### 5.2 Speed

| Setting | Network only | End to end |
|---|---|---|
| Tesla T4, PyTorch FP16, batch 1 (test split) | 8.3 ms (p95 8.9) | **10.1 ms** (p95 10.5) |
| Same model, ONNX FP16 on 2× T4, ISR images (Section 6.2) | 8.2 ms | 12.5 ms |
| Laptop CPU (Core i5-1135G7), ROS 2 node, Gazebo running | – | about 170–190 ms, about 4 FPS |

End to end includes pre-processing and decoding. These numbers are **not comparable** to the paper's 1.84 ms: the paper uses TensorRT, which we did not use, and we measure PyTorch.

### 5.3 Comparison with the paper

| | Paper (YOLOv10-N) | Ours |
|---|---|---|
| mAP@50:95 | 38.5 % | 24.7 % |
| Training images | about 118,000 | 27,000 |
| Epochs | 500 | 100 |
| Evaluation set | COCO val2017 (5,000 images) | own split (1,500 images) |
| Parameters / FLOPs | 2.3 M / 6.7 G | 2.31 M / 6.8 G |

The architecture matches the paper's size; the accuracy gap comes from training budget (about 23 % of the images, 20 % of the epochs). The evaluation sets differ, so the gap is an indication and not an exact measurement. We did not train a longer or larger run to measure how much of the gap closes.

## 6. Ablations and robustness

### 6.1 Ablations: what the paper shows, and what we checked ourselves

The component ablations below are **from the paper** (COCO, 500 epochs, T4 + TensorRT). We did **not** repeat them: each needs a full training run and our budget was one 25-hour run. We report them because they explain the design we implemented.

| YOLOv10-S, paper Tables 2 and 3 | Params | FLOPs | AP | Latency |
|---|---|---|---|---|
| Baseline, one-to-many with NMS | 11.2 M | 28.6 G | 44.9 | 7.07 ms |
| One-to-one head only | 11.2 M | 28.6 G | 43.4 | 2.44 ms |
| Dual assignments (NMS-free) | 11.2 M | 28.6 G | 44.3 | 2.44 ms |
| + efficiency-driven design | 6.2 M | 20.8 G | 44.5 | 2.31 ms |
| + accuracy-driven design (large kernel, PSA) | 7.2 M | 21.6 G | **46.3** | 2.49 ms |

Reading the table: dropping NMS with a one-to-one head alone loses 1.5 AP, dual assignments recover 0.9 of it at the same latency, the efficiency changes remove 45 % of the parameters at no accuracy cost, and the accuracy changes add 1.8 AP for 1 M parameters.

What **we** verified on our own implementation:

* **Gradient isolation (cell 15, test 3).** The one-to-one loss alone gives no gradient to the backbone; the one-to-many loss does. This confirms the dual-head design works as intended in our code.
* **Head removal.** Removing the one-to-many head changes the model from 2.78 M to 2.31 M parameters, i.e. 17 % of training-time parameters cost nothing at deployment.
* **FP32 against FP16.** On 20 ISR images the FP32 and FP16 ONNX models gave 49 and 49 detections, all 49 matched, mean IoU 0.998, mean score difference 0.0007. Half precision is safe for this model.
* **Validation against test.** mAP@50:95, mAP@50 and mAP@75 differ by less than 1 point; AP by object size differs by 1.1 to 1.3 points (Section 5.1).

### 6.2 Robustness to image damage (no fine-tuning)

A robot camera sees blur, noise, compression and bad light. We tested the trained model **without any further training** on three datasets it never saw, each under five simulated damages: low light (brightness × 0.3), horizontal motion blur (15 px), Gaussian noise (σ = 25), JPEG quality 20, and Gaussian blur (9×9, σ = 2). Only classes shared with COCO are scored.

![Figure 4. mAP@50 on three datasets under simulated damage.](figures/fig_robustness.png)

| Dataset | Images | Original mAP@50 | Worst damage | Least harmful |
|---|---|---|---|---|
| ISR indoor RGB-D (6 shared classes) | 2,500 | 71.1 % (mAP@50:95 45.6 %) | Gaussian noise, 20.2 % | Gaussian blur, 66.0 % |
| UA-DETRAC traffic (car, bus) | 100 | 77.7 % (60.1 %) | Gaussian noise, 52.1 % | Gaussian blur, 74.7 % |
| TiROD robot (5 classes) | 100 | 26.6 % (18.2 %) | Motion blur, 4.8 % | Gaussian blur, 21.5 % |

* **Noise** is the most harmful damage on two datasets: the network was trained on clean, sharp COCO photographs and noise corrupts the fine texture it relies on (ISR loses 72 % of its mAP@50).
* **Motion blur** removes the sharp edges that boxes depend on and is the worst case on the robot dataset, which is the case closest to our application.
* **Low light and Gaussian blur** are comparatively mild.
* On the ISR set, the damaged runs also change the recall most: it falls from 57.5 % to 23.7 % under motion blur and 18.4 % under noise, while precision stays near 66–77 % (confidence ≥ 0.25 and IoU ≥ 0.7 on this dataset). The model becomes cautious instead of wrong.
* The same ISR runs fit a **3 GB memory budget** (peak GPU memory 197 MB per T4, peak RAM about 2.3 GB).

Caveats: TiROD and UA-DETRAC use only 100 images each, so those numbers are indicative. The ISR split and its overlap with COCO were not verified. The UA-DETRAC labels we used have no ignore regions and only class numbers, so the "car" and "bus" classes were inferred from frequency and size. On TiROD the model reaches only 1.8 % recall at confidence 0.25 (4 of 221 objects found): COCO-trained weights do not transfer well to the small, low, cluttered view of a mobile robot.

## 7. Deployment on a robot

**Export.** `notebooks/01_…` exports the deploy-mode model (one-to-many head removed, re-parameterised convolutions fused) to ONNX, opset 17: 503 graph nodes, 83 convolutions, one input `images` `[1,3,640,640]` and one output `detections` `[1,300,6]`. The graph contains a `TopK` operator and **no `NonMaxSuppression` operator** (checked by reading the graph); the file is 8.9 MiB.

**ROS 2 node** (`ros2/yolov10n_onnx/yolov10_ros2_node.py`). It subscribes to the camera image, letterboxes it exactly as in training (resize, centre-pad with 114, BGR→RGB, scale 0–1), runs ONNX Runtime, undoes the letterbox, applies a confidence threshold (default 0.25) and publishes `vision_msgs/Detection2DArray` on `/detections` and an annotated image on `/detections_image`. Because the network already returns final boxes, the node needs **no NMS code and no tuned IoU threshold**.

**Simulation test (Gazebo, TurtleBot3 Waffle Pi).** The default world has no COCO objects, so a bus-and-people picture was placed in front of the robot.

| Test | Result |
|---|---|
| Default world, 50 frames | nothing detected (no false alarms) |
| Picture added, robot still, 100 frames | person (mean score 0.69) and bus (0.64) in all 100 frames |
| Robot drives about 1 m to the picture and back, 159 frames | person in 159, bus in 57, a wrong "train" in 6 |

The bus is lost when the robot is close, because the camera then sees only part of it. Videos are in `results/Video/`.

**Limits.** About 4 FPS on a CPU is too slow for fast reactions; a GPU or TensorRT build is the next step. The demo uses one flat picture in one world and shows that the pipeline works, not general accuracy. We did not run the model on a Jetson device (only the 3 GB memory budget was checked, on Kaggle).

## 8. Limitations, what we did not verify, and future work

* **Accuracy** is 13.8 points below the paper because of the smaller training budget; the model was still improving at epoch 100.
* **Ablations** of the paper were not re-run (Section 6.1); only the checks listed there were made on our code.
* **Speed** is PyTorch/ONNX Runtime, not TensorRT; the paper's latency cannot be compared directly. No Jetson measurement.
* **Other datasets:** TiROD and UA-DETRAC results use 100 images; ISR split and COCO overlap not verified. Results for other benchmarks (for example BDD100K) are not in this repository.
* **Weights:** the `.pt` checkpoint is not in the current files; a copy is inside a zip file in the older Git history. The ONNX model, training history and all reports are.

**Future work:** train longer and on all 118k images; fine-tune on robot-camera data with motion-blur and noise augmentation (the weak points in Section 6.2); build a TensorRT engine; train YOLOv10-S for a direct size comparison.

## 9. Conclusion

We rebuilt YOLOv10-N in one PyTorch notebook, following the paper and the official code, checked the NMS-free design in code (gradient isolation, no NMS in the graph, parameter count matching the paper), trained it from scratch to 24.7 % mAP@50:95 on a 27,000-image budget, and showed that it works as the vision module of a simulated ROS 2 robot with a post-processing step reduced to a confidence threshold. The main weaknesses are the accuracy gap to the paper, caused by training budget, and sensitivity to noise and motion blur.

## References

1. A. Wang, H. Chen, L. Liu, K. Chen, Z. Lin, J. Han, G. Ding. *YOLOv10: Real-Time End-to-End Object Detection.* NeurIPS 2024. arXiv:2405.14458. Code: github.com/THU-MIG/yolov10.
2. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
3. TiROD (robot-camera detection dataset); UA-DETRAC (traffic surveillance dataset); ISR RGB-D indoor dataset, as used in the evaluation notebooks.
4. ROS 2, Gazebo, TurtleBot3, ONNX Runtime documentation.

## Appendix: where each number comes from

| Item | File |
|---|---|
| Validation, test metrics | `results/training_run/yolov10n_run/final_report.json`, `final_test_report.json`, `val_vs_test.csv` |
| Per-epoch losses, mAP, timing | `results/training_run/yolov10n_run/weights/training_history.csv` |
| Training settings | `results/training_run/curves_and_reports/training_config.json` |
| Per-class AP | `results/training_run/curves_and_reports/test_per_class_ap.csv` |
| ISR robustness | `results/isr/<condition>/metrics.json`, `results/isr/experiment_report.json` |
| TiROD and UA-DETRAC | `results/tirod_detrac_report.pdf`, `notebooks/02_…_executed.ipynb` |
| ONNX graph facts | `ros2/yolov10n_onnx/yolov10n.onnx`, `model_info.json` |
| Paper numbers | arXiv:2405.14458, Tables 1–3 |
