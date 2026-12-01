# Waste Image Classification with MobileNetV2

A six-class computer-vision project that uses transfer learning with MobileNetV2 and exposes a saved Keras model through a Streamlit image-upload interface.

## Classes
Cardboard · Glass · Metal · Paper · Plastic · Trash

## Inference workflow
1. Load `garbage_classifier.h5`.
2. Accept a JPG, JPEG or PNG image.
3. Convert it to RGB, resize to 160 × 160 and scale pixel values to 0–1.
4. Run model inference and display the three highest-scoring classes.
5. Plot the top scores for easier comparison.

The displayed values are raw model scores, not calibrated probabilities.

## Run the app
```bash
git clone https://github.com/sharau09/Garbage_-Classification_CNN.git
cd Garbage_-Classification_CNN
python -m venv .venv
```
Activate the environment, then:
```bash
pip install streamlit tensorflow pillow numpy matplotlib
streamlit run app.py
```

## Retrain
The training script expects a local `dataset/` directory with one folder per class. The dataset is not committed.

```text
dataset/
├── Cardboard/
├── Glass/
├── Metal/
├── Paper/
├── Plastic/
└── Trash/
```

Run `python train_model.py` to train a MobileNetV2 feature extractor with augmentation, a validation split and early stopping. Confirm the printed class-index mapping matches the order used in `app.py` before using a newly trained model.

## Tech
Python · TensorFlow / Keras · MobileNetV2 · Pillow · NumPy · Streamlit · Matplotlib

## Limitations
The training dataset is supplied by the user and is not included. The committed model's provenance and held-out evaluation metrics should be documented before making accuracy claims. Lighting, background and mixed materials can affect predictions. This is a portfolio demo, not an automated waste-sorting controller.

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
