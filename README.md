# ISTVT — Interpretable Spatial-Temporal Video Transformer for Deepfake Detection

Implementation of the **ISTVT** architecture for binary deepfake detection on the FaceForensics++ dataset. The model processes sequences of face-crop frames through an Xception-based feature extractor followed by a dual-axis (spatial + temporal) transformer encoder, producing a single real/fake logit per clip.

---

## Architecture Overview

```
Input  (B, 6, 3, 300, 300)   — batch of 6-frame face-crop sequences
  │
  ▼
FeatureExtractor              — Xception Entry Flow → (B, 6, 728, 19, 19)
  │
  ▼
Tokenizer                     — flatten spatial grid → (B, 6, 361, 728)
  │
  ▼
SpatialCLSToken               — prepend spatial CLS per frame → (B, 6, 362, 728)
  │
  ▼
TemporalCLSToken              — prepend temporal CLS frame → (B, 7, 362, 728)
  │
  ▼
PositionalEmbedding           — learnable 2-D position table → (B, 7, 362, 728)
  │
  ▼
ISTVTEncoder × 12             — alternating spatial/temporal self-attention
  │
  ▼
ISTVTClassifier               — temporal CLS → (B, 1) logit
```

**Default hyper-parameters:** depth=12, embed\_dim=728, num\_heads=8, mlp\_ratio=4, dropout=0.1, sequence\_length=6, image\_size=300×300.

---

## Dataset

The pipeline expects **FaceForensics++ (c23 compression)** videos organised as:

```
FaceForensics++_C23/
├── original/          # real videos
├── Deepfakes/
├── Face2Face/
├── FaceSwap/
└── NeuralTextures/
```

All four manipulation categories are treated as label 1 (fake); `original` is label 0 (real).

---

## Installation

> Python 3.13+ required. Install in the order below to avoid dependency conflicts.

**Step 1 — PyTorch (CPU)**
```bash
pip install torch==2.9.1 torchvision==0.24.1
```

**Step 1 — PyTorch (GPU / CUDA 12.x)**
```bash
pip install torch==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu124
```

**Step 2 — Face detector** (`--no-deps` avoids a numpy version conflict)
```bash
pip install facenet-pytorch==2.6.0 --no-deps
```

**Step 3 — Everything else**
```bash
pip install opencv-python==4.12.0.88 Pillow==10.4.0 numpy==2.2.6 tqdm==4.67.1
```

---

## Pipeline

### 1. Extract frames

Sample 30 evenly-spaced frames from each video:

```bash
python extract_frames.py
```

Output tree: `extracted_frames/<category>/<video_stem>/frame_NNNNN.jpg`

### 2. Detect and crop faces

Run MTCNN over the extracted frames and save 300×300 face crops:

```bash
python preprocessing/run_face_detection.py

# Override options
python preprocessing/run_face_detection.py --workers 4 --device cuda
python preprocessing/run_face_detection.py --frames /data/frames --output /data/crops
```

Output tree: `cropped_faces/<category>/<video_stem>/<frame>.jpg`

### 3. Train

```bash
python train.py                                   # train from scratch
python train.py --resume checkpoints/last_model.pth   # resume
```

Checkpoints are saved to `checkpoints/`:
- `best_model.pth` — best validation accuracy
- `last_model.pth` — end of every epoch (for resuming)
- `model_dump/` — safetensors weights + `config.json` (used by the detection script)

Training curves are written to `results/istvt_results/`.

**Optimizer:** SGD with momentum=0.9, weight\_decay=1e-4, linear warmup for epoch 1 then cosine annealing.

### 4. Evaluate on the test split

```bash
python evaluate.py
python evaluate.py --checkpoint checkpoints/best_model.pth
```

Prints accuracy, precision, recall, F1, and AUROC.

### 5. Single-clip inference (6 pre-cropped images)

```bash
python inference.py face1.jpg face2.jpg face3.jpg face4.jpg face5.jpg face6.jpg
python inference.py *.jpg --checkpoint checkpoints/best_model.pth --threshold 0.5
```

Output:
```
Probability : 0.9213
Prediction  : FAKE
```

### 6. End-to-end video detection

Accepts a single video file or a folder of videos. Extracts face crops with MTCNN automatically, then runs the model:

```bash
python DeepFake_detection/detection.py video.mp4
python DeepFake_detection/detection.py videos/          # folder
python DeepFake_detection/detection.py video.mp4 --model checkpoints/model_dump --threshold 0.5
```

The `--model` flag accepts either a `model_dump/` directory (safetensors) or a legacy `.pth` checkpoint.

---

## Folder Structure

```
├── config.py                    # single source of truth for all hyper-parameters
├── train.py                     # training loop
├── evaluate.py                  # test-set evaluation
├── inference.py                 # single-clip inference (pre-cropped frames)
├── extract_frames.py            # sample frames from raw .mp4 videos
│
├── models/
│   ├── istvt.py                 # top-level ISTVT nn.Module
│   ├── feature_extractor.py     # Xception Entry Flow
│   ├── tokenizer.py             # spatial flatten → token sequence
│   ├── cls_tokens.py            # spatial + temporal CLS token injection
│   ├── positional_embedding.py  # learnable 2-D positional table
│   ├── istvt_encoder.py         # stack of 12 transformer blocks
│   ├── spatial_attention.py     # within-frame multi-head self-attention
│   ├── temporal_attention.py    # across-frame multi-head self-attention
│   ├── self_subtract.py         # inter-frame difference module
│   ├── transformer_block.py     # single encoder block
│   ├── feed_forward.py          # FFN (MLP) sub-layer
│   ├── classifier.py            # temporal CLS → logit
│   └── baselines/               # ResNet-18, Xception, CNN-LSTM baselines
│
├── datasets/
│   ├── istvt_dataset.py         # main PyTorch Dataset (sequence of face crops)
│   ├── dataloaders.py           # train / val / test DataLoader factory
│   ├── split_utils.py           # deterministic 70/15/15 train-val-test split
│   └── frame_dataset.py         # frame-level dataset (used by baselines)
│
├── preprocessing/
│   ├── run_face_detection.py    # entry point for MTCNN crop pipeline
│   ├── face_detector.py         # MTCNN wrapper
│   └── utils.py                 # task discovery, stats serialisation
│
├── DeepFake_detection/
│   └── detection.py             # end-to-end video → prediction script
│
├── training/
│   └── train_baseline.py        # baseline training loop
│
├── results/
│   ├── istvt_results/           # training / validation loss & accuracy plots
│   ├── baselines/               # confusion matrices, ROC curves, metrics CSV
│   └── interpretability/        # attention rollout and spatial heatmaps
│
└── requirements.txt
```

---

## Configuration

All hyper-parameters live in [config.py](config.py). Key values:

| Parameter | Default | Description |
|---|---|---|
| `SEQUENCE_LENGTH` | 6 | Frames per clip |
| `IMAGE_SIZE` | (300, 300) | Spatial resolution |
| `BATCH_SIZE` | 4 | Training batch size |
| `NUM_EPOCHS` | 5 | Total training epochs |
| `LEARNING_RATE` | 5e-4 | Initial SGD learning rate |
| `DEPTH` | 12 | Transformer encoder depth |
| `EMBED_DIM` | 728 | Token feature dimension |
| `NUM_HEADS` | 8 | Attention heads per block |
| `TRAIN_RATIO` | 0.70 | Train split fraction |
| `VAL_RATIO` | 0.15 | Validation split fraction |

---

## Baseline Comparison

Full per-class metrics and ROC curves are in [results/baselines/](results/baselines/).
