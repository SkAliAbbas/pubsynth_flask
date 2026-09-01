# PubSynth AI Summarizer - ML Integration Guide

## 🤖 What's New: ML Features

Your project now includes a complete **local ML pipeline** for scientific paper processing:

### ML Models Added

1. **Abstractive Summarization** (BART)
   - Model: `facebook/bart-large-cnn`
   - Generates concise summaries of long texts
   - Works offline (no API calls needed)

2. **Named Entity Recognition** (spaCy)
   - Model: `en_core_web_sm`
   - Extracts: persons, organizations, locations, products, etc.
   - Useful for identifying authors, institutions, datasets

3. **Zero-shot Classification** (BART)
   - Model: `facebook/bart-large-mnli`
   - Auto-categorizes papers into: ML, NLP, CV, Biology, Physics, etc.
   - Works with custom labels

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Run the Server

```bash
python app.py
```

The server starts at `http://127.0.0.1:5000`

---

## 📡 API Endpoints

### POST `/api/ml/summarize`
Summarize text using local BART model.

**Request:**
```json
{
  "text": "Long paper text here...",
  "max_length": 150,
  "min_length": 50
}
```

**Response:**
```json
{
  "summary_text": "Concise summary...",
  "score": 0.95,
  "model": "facebook/bart-large-cnn"
}
```

---

### POST `/api/ml/ner`
Extract named entities from text.

**Request:**
```json
{
  "text": "Dr. Jane Smith from MIT published in Nature..."
}
```

**Response:**
```json
{
  "entities": {
    "PERSON": ["Jane Smith"],
    "ORG": ["MIT"],
    "GPE": ["Nature"]
  },
  "total_count": 3,
  "model": "spacy/en_core_web_sm"
}
```

---

### POST `/api/ml/classify`
Classify paper into categories.

**Request:**
```json
{
  "text": "We present a deep learning model for...",
  "labels": ["machine learning", "biology", "physics"]  // optional
}
```

**Response:**
```json
{
  "labels": ["machine learning", "physics", "biology"],
  "scores": [0.92, 0.05, 0.03],
  "model": "facebook/bart-large-mnli"
}
```

---

### POST `/api/ml/analyze`
Run full ML pipeline (summarize + NER + classify).

**Request:**
```json
{
  "text": "Full paper text..."
}
```

**Response:**
```json
{
  "summary": { "summary_text": "...", "score": 0.95 },
  "entities": { "PERSON": [...], "ORG": [...] },
  "classification": { "labels": [...], "scores": [...] }
}
```

---

## 💻 Using from Frontend (JavaScript)

Include `js/ml_client.js` in your HTML:

```html
<script src="/js/ml_client.js"></script>
```

### Example: Summarize Text

```javascript
const text = "Your long paper text...";
const result = await PubSynth.ML.summarize(text);
PubSynth.ML.displaySummary(result);
```

### Example: Extract Entities

```javascript
const result = await PubSynth.ML.extractEntities(text);
PubSynth.ML.displayEntities(result);
```

### Example: Classify Paper

```javascript
const result = await PubSynth.ML.classifyPaper(text);
PubSynth.ML.displayClassification(result);
```

### Example: Full Analysis

```javascript
const result = await PubSynth.ML.analyzeFull(text);
console.log(result); // Contains summary, entities, and classification
```

---

## 🏗️ Project Structure

```
pubsynth_flask/
├── app.py                 # Flask server + ML API endpoints
├── ml_engine.py          # ML models & processing functions ⭐ NEW
├── requirements.txt      # Updated with ML dependencies ⭐ NEW
├── js/
│   ├── nlp.js            # Gemini API client (existing)
│   ├── ml_client.js      # Local ML client ⭐ NEW
│   └── vendor/
├── pages/
│   └── index.html        # Frontend
└── css/
    ├── base.css
    ├── components.css
    └── layout.css
```

---

## ⚙️ Configuration

### Model Cache Location
Models are downloaded to `~/.cache/huggingface/` (or `~/.spacy/`)

### Adjust Model Sizes
To use lighter models (faster, less memory):

```python
# In ml_engine.py, replace:
"facebook/bart-large-cnn" → "facebook/bart-base-cnn"
"en_core_web_sm" → "en_core_web_trf"  (English only, 43MB)
```

---

## 🔄 Integration with Gemini API

You can now use **both** local ML + Gemini API:

- **Local ML**: Fast, offline, privacy-friendly, resource-intensive
- **Gemini API**: Slower, online, better quality, requires API key

**Best practice:** Use local ML for quick summaries/classification, Gemini API for detailed analysis.

---

## 📊 Performance

| Task | Model | Speed | Memory | Quality |
|------|-------|-------|--------|---------|
| Summarize | BART | ~10s | 4GB | Very High |
| NER | spaCy | <1s | 50MB | High |
| Classify | BART | ~5s | 4GB | High |

*Times vary based on text length and hardware*

---

## 🐛 Troubleshooting

### Error: "spaCy model not found"
```bash
python -m spacy download en_core_web_sm
```

### Error: "CUDA out of memory"
Models use CPU by default. If GPU available:
```python
# In ml_engine.py:
_summarizer = pipeline("summarization", model="...", device=0)
```

### Models Too Slow?
Use smaller variants:
```python
# Replace in ml_engine.py:
"facebook/bart-large-cnn" → "facebook/bart-base-cnn"
```

---

## 📚 Dependencies

- **transformers** - Hugging Face NLP models
- **torch** - PyTorch deep learning framework
- **spacy** - NLP processing
- **scikit-learn** - ML utilities
- **numpy** - Numerical computing
- **Flask** - Web framework

---

## 🎯 Next Steps

1. **Integrate into UI**: Add buttons to trigger ML endpoints
2. **Hybrid Mode**: Combine local ML + Gemini API for best results
3. **Fine-tuning**: Train models on scientific paper dataset
4. **API Keys**: Store in `.env` file for production
5. **Caching**: Cache model outputs to speed up repeated requests

---

Enjoy your AI-powered paper summarizer! 🚀
