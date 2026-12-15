# SentinelVision

SentinelVision classifies photos as cardboard, glass, metal, paper, plastic or trash. It compares a ResNet18 model trained by transfer learning with a linear SVM trained on frozen image features.

## Prepare the images

```sh
pip install -e ".[dev]"
python scripts/download_dataset.py
```

Despite its name, the script only creates folders. Add images you have permission to use to the matching folders under `data/raw/`. Keep datasets and model weights out of Git.

    data/raw/
      cardboard/
      glass/
      metal/
      paper/
      plastic/
      trash/

## Train and evaluate

```sh
python scripts/split_dataset.py --input data/raw --output data/processed
python -m sentinel_vision.train --config configs/config.yaml
python -m sentinel_vision.evaluate --checkpoint artifacts/best.pt --data data/processed/test
```

## Try a photo

Start the API with `uvicorn api.main:app --reload`. Check `GET /health` to see whether the model loaded. Send a photo to `POST /predict` in a multipart field named `file`.

For the Streamlit interface, run `streamlit run app.py`.

## Limits

A high confidence score can still accompany a wrong prediction, especially for unfamiliar materials. Verify disposal decisions with a person. See the [model card](docs/model-card.md) and [development plan](docs/30-day-plan.md).
