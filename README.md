# NLP-Powered Clinical Explainability for Medical Image Classification

A pipeline that classifies medical images, generates visual explanations (GradCAM), and uses an LLM to produce plain-language clinical explanations.

## Project Structure

```
clinical-xai-nlp/
├── data/                  # Dataset downloads (auto-managed by MedMNIST)
├── checkpoints/           # Saved model weights
├── outputs/
│   ├── plots/             # Training curves, confusion matrices
│   ├── gradcam/           # GradCAM visualizations
│   ├── reports/           # Structured JSON reports per image
│   └── explanations/      # LLM-generated explanation cards
├── src/
│   ├── step1_load_data.py
│   ├── step2_build_model.py
│   ├── step3_train.py
│   ├── step4_evaluate.py
│   ├── step5_gradcam.py
│   ├── step6_feature_extraction.py
│   ├── step7_llm_explanations.py
│   └── step8_analysis.py
├── notebooks/
│   └── exploration.ipynb
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Phases

- **Phase 1**: Dataset & Classifier (Steps 1-4)
- **Phase 2**: GradCAM Visual Explanations (Step 5)
- **Phase 3**: Structured Feature Extraction (Step 6)
- **Phase 4**: LLM-Powered Explanations (Step 7)
- **Phase 5**: Analysis & Evaluation (Step 8)
- **Phase 6**: Report Writing
