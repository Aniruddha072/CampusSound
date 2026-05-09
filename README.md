<div align="center">

# 🎙️ CampusSound

### AI-powered environmental sound classification and campus noise intelligence

[![CI](https://github.com/Aniruddha072/CampusSound/actions/workflows/ci.yml/badge.svg)](https://github.com/Aniruddha072/CampusSound/actions)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-12%20passing-22C55E)](tests/)

*Real-world data collection · Multi-model experimentation · Cross-dataset transfer learning*

</div>

---

## What is this?

**CampusSound** is a research ML pipeline that classifies environmental sounds using real campus audio collected at 18 locations across a university campus.

It answers a real engineering problem:

> *"Can a model trained on public urban sound datasets generalize to real-world campus noise?"*

Three parallel methods are implemented and compared — from classical ML (MFCC + Random Forest) to deep learning (CNN on mel spectrograms) to transfer learning (YAMNet embeddings).

---

## Pipeline Architecture

![Pipeline Architecture](docs/screenshots/pipeline_architecture.png)

---

## Results

### Confusion Matrix — YAMNet Head (UrbanSound8K → Campus)

![Confusion Matrix](docs/screenshots/confusion_matrix.png)

### Training History

![Training Curves](docs/screenshots/training_curves.png)

### Per-Class Performance

![Per-Class Metrics](docs/screenshots/per_class_metrics.png)

### Real Campus Audio — Log-Mel Spectrogram

> Actual recording from the campus cafeteria. The spectrogram clearly shows the broadband energy signature of crowd chatter.

![Mel Spectrogram](docs/screenshots/mel_spectrogram.png)

---

## Models

| Model | Input Features | Method |
|---|---|---|
| **Random Forest** | MFCC mean+std (80-dim) | Classical ML |
| **SVM** | MFCC features | Classical ML |
| **CNN** | Log-mel spectrogram (128×128) | Deep learning |
| **YAMNet + Dense Head** | YAMNet embeddings (1024-dim, frozen) | Transfer learning |

**Cross-dataset evaluation** — Train on UrbanSound8K, test on Campus. Train on ESC-50, test on UrbanSound8K.

---

## Dataset

### 🎤 Campus Sound (Custom — collected by us)

| Property | Value |
|---|---|
| Recording locations | 18 campus locations |
| Total clips | 164 audio segments |
| Clip duration | 4–5 seconds |
| Sample rate | 16 kHz |
| Classes | `car_horn`, `engine_idling`, `chatter`, `street_music`, `background` |

**Locations recorded:** Canteen · Cafeteria · Reading Hall · Gate 1–4 · Sports Complex · Art Circle · Dharmaraj Chowk · and more.

> Sample audio files are in `data/campus_sample/`. Full dataset available upon institutional request.

### 📦 Public Datasets

| Dataset | Size | Classes |
|---|---|---|
| [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) | 8,732 clips | 10 urban sounds |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | 2,000 clips | 50 environmental sounds |

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/Aniruddha072/CampusSound.git
cd CampusSound

# 2. Install
pip install -r requirements.txt

# 3. Run
python scripts/train.py --method yamnet
```

### Download datasets (optional)
```bash
cp .env.example .env          # Add your Kaggle API key
python scripts/download_datasets.py --all
```

### Run the full pipeline notebook
```bash
jupyter notebook notebooks/Cross_Dataset_Audio_Classification_Full_Pipeline.ipynb
```

---

## Project Structure

```
CampusSound/
├── config.py                   ← Central config (env-aware, no hardcoded paths)
├── requirements.txt
├── pyproject.toml              ← Black · isort · pytest · mypy
│
├── data/
│   ├── campus_sample/          ← 10 sample campus .wav files ✅
│   └── metadata/               ← CSV annotations for all datasets
│
├── notebooks/
│   └── Cross_Dataset_Audio_Classification_Full_Pipeline.ipynb ⭐
│
├── src/
│   ├── embeddings/             ← YAMNet + OpenL3 extractors
│   ├── models/                 ← RF · CNN · YAMNet Head
│   ├── preprocessing/          ← Load · MFCC · Log-mel · Augment
│   ├── evaluation/             ← Metrics · ROC-AUC · JSON export
│   ├── visualization/          ← Plots · t-SNE · Confusion matrices
│   └── utils/                  ← Logger · I/O helpers
│
├── scripts/
│   ├── train.py                ← CLI training entry point
│   └── download_datasets.py    ← Kaggle dataset downloader
│
├── results/
│   ├── confusion_matrices/     ← Saved CM plots
│   ├── graphs/                 ← Training curves + metrics
│   └── metrics/                ← JSON metric exports
│
├── docs/architecture/          ← Pipeline diagrams + Mermaid
└── tests/                      ← 12 unit tests, all passing ✅
```

---

## Engineering Highlights

- **No hardcoded paths** — `config.py` uses `pathlib.Path` and env vars, works on Windows/Linux/Colab
- **Modular `src/` layout** — importable as a package; each module has a single responsibility
- **Full logging** — `logging` throughout, no bare `print()` calls
- **Error handling** — YAMNet/OpenL3 extractors handle missing files and failed reads gracefully
- **12 unit tests** — config, preprocessing shapes, evaluation metrics
- **GitHub Actions CI** — lint (Black, isort, flake8) + tests on Python 3.10 & 3.11

---

## Future Improvements

- [ ] Real-time classification via microphone stream
- [ ] Campus noise heatmap visualization
- [ ] Edge deployment (TFLite / ONNX export)
- [ ] More locations and sound classes
- [ ] Mobile app integration

---

## Research

This is a B.Tech final year project on **cross-dataset environmental sound classification and campus noise intelligence**.

See [`docs/architecture/pipeline.md`](docs/architecture/pipeline.md) for the full pipeline diagram and methodology.

---

## License

MIT — see [LICENSE](LICENSE).

**Author:** [Aniruddha](https://github.com/Aniruddha072)
