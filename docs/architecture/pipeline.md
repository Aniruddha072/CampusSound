# Pipeline Architecture

## Overview

CampusSound implements a cross-dataset audio classification pipeline with three parallel methods.

```mermaid
flowchart TD
    A[Raw Audio Files] --> B[Preprocessing]
    B --> C1[MFCC Extraction\n80-dim vector]
    B --> C2[Log-Mel Spectrogram\n128×128]
    B --> C3[YAMNet Embeddings\n1024-dim frozen]

    C1 --> D1[Random Forest\nor SVM]
    C2 --> D2[CNN\n2D Convolutional]
    C3 --> D3[Dense Head\nFine-tuned classifier]

    D1 --> E[Evaluation]
    D2 --> E
    D3 --> E

    E --> F1[Accuracy / F1]
    E --> F2[Confusion Matrix]
    E --> F3[t-SNE Embedding Plot]
    E --> F4[ROC Curves]
```

---

## Cross-Dataset Evaluation

```mermaid
flowchart LR
    subgraph Train
        U8K[UrbanSound8K\n8732 clips]
        ESC[ESC-50\n2000 clips]
    end

    subgraph Test
        CAM[Campus Dataset\n164 clips]
    end

    U8K -- "Urban → Campus" --> CAM
    ESC -- "ESC → Campus" --> CAM
    U8K -- "Urban → ESC" --> ESC
    ESC -- "ESC → Urban" --> U8K
```

---

## Audio Processing Pipeline

```mermaid
flowchart LR
    WAV[.wav / .opus file]
    --> LOAD[librosa.load\nsr=16000, mono]
    --> NORM[Peak normalize]
    --> PAD[Pad / Trim to 4s]

    PAD --> MFCC[40 MFCCs\nmean+std → 80-d]
    PAD --> MEL[Log-mel\n128 × 128]
    PAD --> YAMNET[YAMNet model\n→ 1024-d embedding]
```

---

## Module Dependencies

```
config.py
    ↑
src/
├── preprocessing/audio.py       ← uses config.SR, N_MELS, etc.
├── embeddings/yamnet_embeddings.py  ← uses config.YAMNET_MODEL_URL
├── embeddings/openl3_embeddings.py
├── models/random_forest.py      ← pure sklearn, no config deps
├── models/yamnet_head.py        ← uses config.EPOCHS, BATCH_SIZE
├── models/transformer.py        ← CNN model
├── evaluation/metrics.py        ← pure sklearn/numpy
├── visualization/plots.py       ← matplotlib/seaborn
└── utils/
    ├── logger.py                ← standalone
    └── io.py                    ← uses pandas
```
