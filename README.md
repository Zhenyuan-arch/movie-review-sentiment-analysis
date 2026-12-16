# Movie Review Sentiment Analysis

An end-to-end Natural Language Processing (NLP) project comparing traditional machine learning, deep learning, and transformer-based approaches for binary sentiment classification on IMDb movie reviews.

## Live Demo

- [Interactive Streamlit Application](https://movie-review-sentiment-zhenyuan.streamlit.app/)
- [Fine-tuned DistilBERT Model](https://huggingface.co/xiaoweijun/imdb-distilbert-sentiment)

Try the interactive application to compare sentiment predictions from Logistic Regression, Bidirectional LSTM, and DistilBERT.

## Project Overview

This project investigates the trade-off between predictive performance and computational efficiency across three sentiment classification models:

- **Logistic Regression with TF-IDF**
- **Bidirectional LSTM**
- **Fine-tuned DistilBERT**

The project covers data preprocessing, exploratory data analysis, model development, hyperparameter selection, final evaluation, error analysis, and interactive application development.

## Dataset

The IMDb Movie Review Dataset contains 50,000 labeled movie reviews with balanced positive and negative sentiment classes.

| Dataset Split | Samples |
|---|---:|
| Training | 20,000 |
| Validation | 5,000 |
| Testing | 25,000 |
| Total | 50,000 |

The official test set was reserved for final model evaluation.

## Model Architecture

### 1. Logistic Regression

- TF-IDF text representation
- Traditional machine learning baseline
- Efficient training and prediction

### 2. Bidirectional LSTM

- Tokenization and vocabulary construction
- Embedding-based text representation
- Bidirectional sequential learning

### 3. DistilBERT

- Pretrained transformer architecture
- Contextual text representations
- Fine-tuning for binary sentiment classification

## Final Test Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 89.58% | 89.12% | 90.17% | 89.64% |
| Bidirectional LSTM | 82.40% | 83.66% | 80.52% | 82.06% |
| DistilBERT | **91.32%** | **93.12%** | 89.24% | **91.14%** |

![Final Model Performance](figures/final_test_performance.png)

DistilBERT achieved the highest accuracy and F1 score, while Logistic Regression provided competitive performance with substantially lower computational requirements.

## Error Analysis

Model performance was further evaluated across different review lengths and the presence of negation.

### Review Length

| Model | Short | Medium | Long |
|---|---:|---:|---:|
| Logistic Regression | 90.26% | 89.46% | 89.52% |
| Bidirectional LSTM | 86.66% | 84.89% | 75.34% |
| DistilBERT | 93.07% | 93.17% | 86.75% |

![Review Length Analysis](figures/review_length_analysis.png)

### Negation Analysis

![Negation Analysis](figures/negation_analysis.png)

### Model Agreement

- All three models correctly classified 18,914 reviews.
- All three models incorrectly classified 734 reviews.
- DistilBERT was the only correct model on 905 reviews.

These findings demonstrate the importance of evaluating model behavior beyond overall accuracy.

## Confusion Matrices

![Final Test Confusion Matrices](figures/final_test_confusion_matrices.png)

## Interactive Streamlit Application

An interactive Streamlit application was developed to demonstrate the trained models and communicate experimental findings.

The application includes three sections:

- **Sentiment Prediction:** Predict movie review sentiment using trained models.
- **Model Performance:** Compare classification metrics and computational efficiency.
- **Error Analysis:** Explore model behavior across different review characteristics.

## Repository Structure

- `figures/` — Experimental visualizations
- `models/` — Trained model artifacts and configurations
- `results/` — Evaluation metrics and analytical results
- `app.py` — Interactive Streamlit application
- `requirements.txt` — Python dependencies
- `Movie_Review_Sentiment_Analysis.ipynb` — Complete experimental workflow

## Installation

Clone the repository:

```bash
git clone https://github.com/Zhenyuan-arch/movie-review-sentiment-analysis.git
cd movie-review-sentiment-analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

After restoring the required model weights and prediction data, launch the application:

```bash
streamlit run app.py
```

**Note:** DistilBERT model weights are automatically downloaded from Hugging Face when local weights are unavailable. The application uses lightweight evaluation summaries instead of the full prediction dataset.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Matplotlib
- Seaborn
- Streamlit
- Google Colab

## Key Findings

- DistilBERT achieved the strongest overall classification performance.
- Logistic Regression remained a competitive and computationally efficient baseline.
- Bidirectional LSTM demonstrated greater sensitivity to review length.
- Error analysis provided additional insights into model limitations and prediction behavior.
- Model selection should consider both predictive performance and computational cost.

## Future Improvements

- Additional transformer architectures
- Improved handling of long reviews
- Model explainability and interpretation
- Cloud-based application deployment
- Further optimization of inference efficiency

## Author

Zhenyuan Wei

## Acknowledgments

This project uses the IMDb Large Movie Review Dataset and open-source machine learning and natural language processing libraries.
