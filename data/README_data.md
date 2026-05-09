# Data — CampusSound

This directory contains dataset metadata and sample audio files.

---

## Structure

```
data/
├── campus_sample/          ← 10 sample campus .wav clips (git-tracked)
├── esc50/                  ← ESC-50 metadata (audio downloaded separately)
│   └── meta/esc50.csv
└── metadata/
    ├── campus_annotations.csv       ← Full campus dataset annotations
    └── UrbanSound8K.csv             ← UrbanSound8K fold metadata
```

---

## Campus Sound Dataset

### Recording Methodology

Audio was recorded using mobile devices (smartphone microphones) at 18 campus locations.
Each recording was trimmed to 5-second segments at 16 kHz sample rate.

### Locations Recorded

| Location | Class (primary) |
|---|---|
| Canteen | chatter |
| Cafeteria Arch | chatter |
| College Chowk | chatter |
| Reading Hall | chatter |
| Gate 1–4 | car_horn, engine_idling |
| Dharmaraj Chowk | car_horn, engine_idling |
| Art Circle | street_music |
| Sports Complex | background |
| Ground | background |
| Parnakuti, OSM, Suyog, Railway Station | mixed |

### Sound Classes

| Class | Description |
|---|---|
| `car_horn` | Vehicle horns at gates and roads |
| `engine_idling` | Continuous traffic/vehicle engine noise |
| `chatter` | Multiple people talking (crowd, cafeteria, hallway) |
| `street_music` | Music from performers or events |
| `background` | Ambient noise, wind, quiet areas |

### Annotation CSV Fields

| Field | Description |
|---|---|
| `file` | Clip filename (without extension) |
| `class` | Sound class label |
| `lat`, `lon` | GPS coordinates of recording location |
| `timestamp` | Time of recording |
| `notes` | Human description of the audio content |
| `rms` | Root-mean-square amplitude |
| `dbfs` | Decibels relative to full scale |
| `duration_s` | Clip duration in seconds |
| `samplerate` | Original sample rate |
| `too_quiet` | Flag for clips with very low amplitude |
| `matched_path` | Relative path to audio file |

---

## Privacy Considerations

- GPS coordinates refer to general campus areas, not private spaces.
- No voice/speech is individually identifiable — all recordings capture ambient crowd/environment sounds.
- Campus name is not encoded in the data files.
- Full raw audio dataset is available upon request from the institution; it is **not** committed to this repository.

---

## Downloading External Datasets

```bash
# UrbanSound8K
python scripts/download_datasets.py --dataset urbansound8k --output data/raw/

# ESC-50
python scripts/download_datasets.py --dataset esc50 --output data/raw/
```

Requires Kaggle API credentials in `.env` (see `.env.example`).
