# Sentiment Analysis Comparison (Ollama vs OpenAI)

This project evaluates how well different LLMs perform sentiment classification against a labeled dataset.

It:
- Reads a CSV file with **no header**
- Uses either a **local Ollama model (e.g. Mistral)** or a **hosted OpenAI GPT model**
- Predicts sentiment (`positive`, `neutral`, `negative`) for each row
- Compares predictions to ground-truth labels
- Reports **accuracy**, **confusion matrix**, and **classification metrics**
- Allows side-by-side comparison between local and hosted models

---

## Input Data Format

The script expects a CSV with **exactly four columns**, no header:

```text
id,topic,label,text
```

## Project Setup

### 1. Create a project directory

```bash
mkdir sentiment-analysis-test
cd sentiment-analysis-test
```

Create and activate a virtual environment

Create a local virtual environment (no global installs):

```bash
python3 -m venv env
```

Activate it:

```bash
source env/bin/activate
```

Your shell prompt should now show:

```bash
(env)
```

3. Install dependencies

With the virtual environment active:

```bash
pip install -r requirements.txt
```

4. Create and configure .env

Create a .env file in the project root:

```bash
touch .env
```

Add your configuration:

```bash
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx
OLLAMA_BASE_URL=http://localhost:11434
```

5. Set up Ollama (local models)

Install and start Ollama, then pull a model:

```bash
ollama pull mistral
ollama serve
```

You can replace mistral with any supported Ollama model.

6. Verify the setup

With everything configured:

```bash
python score_sentiment_ollama.py --path data.csv --limit 5
```

If this runs without errors, the environment is correctly set up.

## Running the Script

### Compare Ollama and OpenAI (default)
```bash
python score_sentiment_ollama.py --path data.csv --backend both
```

### Ollama only (local model)
```bash
python score_sentiment_ollama.py \
  --path data.csv \
  --backend ollama \
  --ollama-model mistral
```

### OpenAI only (hosted GPT)
```bash
python score_sentiment_ollama.py \
  --path data.csv \
  --backend openai \
  --openai-model gpt-4o-mini
```

### Limit rows (useful for quick testing)
```bash
python score_sentiment_ollama.py --path data.csv --limit 50
```

##vOutput

For each backend, the script prints:
- Number of rows evaluated
- Number of valid predictions
- Accuracy
- Confusion matrix (rows = true labels, columns = predicted labels)
- Precision, recall, and F1-score per class

Example output:

```bash
Backend: ollama
Accuracy: 0.42

Confusion matrix (rows=gold, cols=pred):
          positive  neutral  negative
positive        10        2        18
neutral          1        5         3
negative         0        1        20
```

### Interpreting Results

Accuracy alone can be misleading. Always inspect the confusion matrix.

If your dataset labels toxic or violent language as Positive, models may predict Negative. This reflects a label-definition mismatch, not a model failure.

Metrics for classes with no samples are automatically handled using zero_division=0.