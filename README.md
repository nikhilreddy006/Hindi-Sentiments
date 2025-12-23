# Hindi Sentiments Analysis

A Streamlit application for analyzing sentiment in Hindi text using XLM-RoBERTa and Bi-LSTM.

## Setup

### 1. Install Dependencies
You can install the required libraries using pip:

```bash
pip install streamlit torch transformers sentencepiece scikit-learn pandas numpy matplotlib seaborn tqdm
```

*Note: If `pip` is not in your path, try `python3 -m pip install ...`*

### 2. Run the Application
Start the web interface with the following command:

```bash
streamlit run app.py
```

*Note: If `streamlit` is not in your path, use:*
```bash
python3 -m streamlit run app.py
```

## Project Structure
- `app.py`: Main Streamlit application interface.
- `model.py`: Neural network architecture (XLM-RoBERTa + Bi-LSTM).
- `training.py`: Training logic and testing utilities.
- `data_preprocessing.py`: Text cleaning and dataset preparation.
