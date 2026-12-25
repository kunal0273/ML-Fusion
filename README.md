# ATTDIAS
### AI Text and Tabular Data Integrity Analysis System

ATTDIAS is a research-oriented AI application designed to analyze textual content for AI-generated text patterns and screen tabular datasets for statistical irregularities that may indicate data integrity concerns.

The project combines transformer-based text analysis with statistical screening methods in a unified Streamlit interface.

## Features

### 1. AI Text Analysis
- DeBERTa-based text classification model
- Analyzes text and returns model predictions with confidence scores
- Model checkpoint and tokenizer retrieved from Hugging Face

### 2. Tabular Data Integrity Screening
- CSV dataset analysis
- GRIM and SPRITE statistical tests for eligible integer response data
- Duplicate row analysis
- Numerical rounding pattern analysis
- Statistical screening indicators

**Note:** Tabular screening results are statistical indicators, not definitive proof of fabricated data or a trained fabrication probability.

## System Architecture

- **Frontend:** Streamlit
- **Text Model:** DeBERTa-v2
- **Deep Learning Framework:** PyTorch
- **Data Processing:** Pandas, NumPy
- **Tabular Analysis:** Statistical screening methods
- **Model Repository:** Hugging Face
- **Programming Language:** Python

## Project Structure

```text
ML-Fusion/
├── app.py
├── test_deberta.py
├── tabular_detector.py
├── requirements.txt
├── README.md
└── models/                 
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/kunal0273/ML-Fusion.git
cd ML-Fusion
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Authenticate with Hugging Face if required to access the private model repository:

```bash
hf auth login
```

Run the application:

```bash
streamlit run app.py
```

## Model Repository

The DeBERTa model is hosted separately on Hugging Face:

[ATTDIAS-DeBERTa](https://huggingface.co/ksjpr15487/ATTDIAS-DeBERTa)

The model repository is private and requires authorized access.

## Research & Development

ATTDIAS is an ongoing project exploring AI text analysis and statistical data integrity screening.

The system is intended as an analytical aid and should not be treated as a definitive detector of AI-generated text or fabricated data.

## Technologies

Python · Streamlit · PyTorch · DeBERTa · Hugging Face · Pandas · NumPy · Scikit-learn · XGBoost

## Author

**Kunal Sharma**

GitHub: [kunal0273](https://github.com/kunal0273)
