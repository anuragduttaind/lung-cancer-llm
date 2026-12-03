# Lung Cancer Prediction with ML, DL and an LLM Explanation

A Random Forest and a Keras neural network predict lung cancer (YES/NO) from 15 patient features, and Llama 3 explains the result in plain language. Both models reach only about 50% test accuracy, because the dataset shows almost no learnable signal.

## Overview
The dataset has 3,000 patient records and 16 columns: gender, age, smoking, yellow fingers, anxiety, peer pressure, chronic disease, fatigue, allergy, wheezing, alcohol consumption, coughing, shortness of breath, swallowing difficulty, chest pain, and the target `LUNG_CANCER`. Two models are trained and compared. The prediction for one test patient and the metrics of both models are then sent to Meta Llama 3 (8B Instruct) through the Hugging Face router API, which returns a JSON explanation.

## Pipeline
```mermaid
flowchart LR
    D[3,000 patient records<br/>15 features] --> P[Encode, split 80/20,<br/>StandardScaler]
    P --> RF[Random Forest<br/>200 trees]
    P --> NN[Keras network<br/>64-32-1]
    RF --> M[Prediction, confidence<br/>and metrics]
    NN --> M
    M --> LLM[Llama 3 8B Instruct]
    LLM --> J[JSON explanation<br/>in plain language]
```

## Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest (200 trees) | 0.493 | 0.490 | 0.503 | 0.497 |
| Neural network (64-32-1, 25 epochs) | 0.458 | 0.453 | 0.433 | 0.443 |

The numbers come from the saved outputs of the notebook (20% test split, 600 rows). For a YES/NO target, about 50% accuracy is the same as random guessing. The neural network reaches about 74% accuracy on the training data but only 46% on the test data, so it learns noise, not patterns. The honest conclusion is that these features do not predict `LUNG_CANCER` in this dataset. A next step is to check the features against the target (for example with correlations or feature importance) before trying more complex models.

This is a learning project. It is not a medical tool and must not be used for diagnosis.

## Approach
- Encode `GENDER` (M=1, F=0) and `LUNG_CANCER` (YES=1, NO=0).
- Split the data 80/20 (`random_state=42`) and scale the features with `StandardScaler`.
- Train a `RandomForestClassifier` and a Keras `Sequential` network (Dense 64 ReLU, Dense 32 ReLU, Dense 1 sigmoid, Adam, binary cross-entropy).
- Evaluate both models with accuracy, precision, recall and F1.
- Predict one test sample with the Random Forest and build an LLM prompt from the real prediction, confidence and metrics.
- Call Llama 3 through the Hugging Face router API and ask for a JSON answer with the prediction, confidence, ML vs DL comparison and explanation.

## Project structure
```
.
├── notebooks/
│   └── lung-cancer-prediction-llm.ipynb
├── README.md
└── requirements.txt
```

## Run locally
The dataset is not included in this repository. Put the CSV file (3,000 rows, columns as listed above) at `data/lung-cancer.csv`.

```bash
git clone https://github.com/anuragduttaind/lung-cancer-llm.git
cd lung-cancer-llm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export HF_API_TOKEN=your_hugging_face_token
jupyter notebook notebooks/lung-cancer-prediction-llm.ipynb
```

The saved outputs in the notebook are from the original run in Google Colab. The data path and the LLM prompt cell were changed after that run, and the old LLM answer was removed because it was based on placeholder numbers.

## Tech stack
Python, pandas, scikit-learn, TensorFlow/Keras, Hugging Face Inference API (Llama 3 8B Instruct), Jupyter
