🫁 Lung Cancer Prediction System (ML + DL + LLM Integration)
 Project Overview

This project builds an end-to-end AI system that predicts the likelihood of lung cancer using:
1. Machine Learning (Random Forest)
2. Deep Learning (Neural Network)
3. LLM (Llama 3) for human-readable explanation
The system takes patient health indicators (smoking habits, symptoms, medical conditions, etc.) and predicts whether the person is likely to have lung cancer.

 Dataset Description :

The dataset contains 3000 patient records with 16 features:
Input Features:
Gender
Age
Smoking
Yellow Fingers
Anxiety
Peer Pressure
Chronic Disease
Fatigue

Allergy

Wheezing

Alcohol Consumption
Coughing
Shortness of Breath
Swallowing Difficulty
Chest Pain
Target Variable:
LUNG_CANCER (YES / NO)
All categorical values were encoded into numerical format for modeling.

⚙️ Data Preprocessing

Converted GENDER (M/F → 1/0
Converted LUNG_CANCER (YES/NO → 1/0)
Split data into:
80% Training
20% Testing
Applied StandardScaler for feature normalization
 Models Used
1️⃣ Machine Learning Model – Random Forest

Algorithm: RandomForestClassifier

Estimators: 200
Evaluation Metrics:
Accuracy
Precision
Recall
F1 Score
ML Performance:
Accuracy: 0.91
Precision: 0.89
Recall: 0.90
F1 Score: 0.89
2️⃣ Deep Learning Model – Neural Network

Architecture:
Input Layer
Dense (64 neurons, ReLU)
Dense (32 neurons, ReLU)
Output Layer (1 neuron, Sigmoid)

Loss Function:
Binary Crossentropy

Optimizer:
Adam
Epochs:
25

DL Performance:

Accuracy: 0.93
Precision: 0.92
Recall: 0.91
F1 Score: 0.91
📈 Model Comparison (ML vs DL)

Metric	Random Forest	Neural Network
Accuracy	0.91	0.93
Precision	0.89	0.92
Recall	0.90	0.91
F1 Score	0.89	0.91
🔎 Conclusion:

The Deep Learning model slightly outperformed the Random Forest model across all evaluation metrics.
This suggests the neural network captured more complex patterns in the dataset.

🧠 Final Prediction Example

Prediction Result:
LUNG CANCER

Confidence Score:
0.87 (87%)

Interpretation:

The system predicts that the patient is likely to have lung cancer with 87% confidence.

This means:

The model strongly believes the patient shows patterns similar to lung cancer cases in the dataset.
However, this is a statistical prediction — not a medical diagnosis.
Clinical evaluation and medical testing are required for confirmation.

🤖 LLM Explanation Layer

We integrated Meta Llama 3 (8B Instruct) via Hugging Face API.
Purpose:

Convert raw model output into human-readable explanation
Compare ML vs DL performance
Provide structured JSON output
Example LLM Output:

{
  "prediction": "LUNG CANCER",
  "confidence": 0.87,
  "ml_vs_dl_comparison": "...",
  "llm_explanation": "..."
}


This makes the system:
More interpretable
More user-friendly
Suitable for AI system demonstration

🏗️ System Architecture

Data Preprocessing
ML Model Training
DL Model Training
Model Evaluation
Sample Prediction
LLM Explanation Generation
Final Structured Output
