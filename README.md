# FashionMNIST Classifier API

A lightweight **FastAPI** service that serves a CNN trained on [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist), classifying clothing images into 10 categories.

## Categories

T-shirt/top · Trouser · Pullover · Dress · Coat · Sandal · Shirt · Sneaker · Bag · Ankle boot

## Project Structure

```
├── app.py            # FastAPI server with /predict endpoint
├── model.py          # SimpleCNN architecture & model loader
├── best_fashion_mnist_model.pth  # Trained weights (not tracked in git)
├── sample-dataset-fashionmnist.ipynb  # Training / exploration notebook
├── requirements.txt  # pip dependencies
└── environment.yml   # Conda environment spec
```

## Setup

### Option A — Conda (recommended)

```bash
conda env create -f environment.yml
conda activate fashion-mnist-api
```

### Option B — pip

```bash
python -m venv .venv
.venv\Scripts\activate    # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## Running the Server

```bash
uvicorn app:app --reload --port 8000
```

The API docs are available at [http://localhost:8000/docs](http://localhost:8000/docs).

## API Endpoints

| Method | Path       | Description                              |
|--------|------------|------------------------------------------|
| `GET`  | `/`        | Health check — returns server status      |
| `POST` | `/predict` | Classify a base64-encoded clothing image |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "<base64-encoded-image>"}'
```

### Example Response

```json
{
  "predicted_class": "Sneaker",
  "class_index": 7,
  "confidence": 0.9842,
  "probabilities": {
    "T-shirt/top": 0.0001,
    "Trouser": 0.0003,
    "Sneaker": 0.9842,
    "...": "..."
  }
}
```

## Model

**SimpleCNN** — a single-conv-layer CNN designed for 28×28 grayscale images:

```
Conv2d(1→16, 5×5) → ReLU → MaxPool(2) → Dropout(0.3) → Linear(3136→10)
```

## License

This project is part of a personal ML learning journey.
