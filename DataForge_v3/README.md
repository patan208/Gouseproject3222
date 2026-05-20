# DataForge — AI Dataset Generation Platform

A local web app like Google NotebookLM, but for building labeled news/article datasets.
Enter any topic, phrase, or full question — AI normalizes it — and get a labeled CSV dataset.

## Features
- ✅ Accepts full sentences, questions, or keywords (not just single words)
- ✅ Searches up to 1,000 links across 7 sources (DuckDuckGo, Google News, GDELT, Reddit, HN, Bing, Wikipedia)
- ✅ Dataset size control: Small (~100MB) → XL (10GB) → Unlimited
- ✅ Live terminal with real-time log streaming
- ✅ Sentiment analysis (POSITIVE / NEGATIVE / NEUTRAL per article)
- ✅ Topic clustering (TF-IDF + KMeans)
- ✅ One-click CSV download

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the server
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

## Usage Examples
- `"Tell me about climate change"` → searches "climate change"
- `"What is machine learning?"` → searches "machine learning"  
- `"blockchain"` → searches "blockchain"
- `"AI in healthcare 2024"` → searches "AI in healthcare 2024"

## Size Presets
| Preset | Max Links | Size Limit | Use Case |
|--------|-----------|------------|---------|
| Small  | 50        | ~100 MB    | Quick test |
| Medium | 200       | 2 GB       | Normal use |
| Large  | 500       | 5 GB       | Research |
| XL     | 1000      | 10 GB      | Big dataset |
| ∞      | 1000      | No limit   | Maximum |

## Output CSV Columns
| Column | Description |
|--------|-------------|
| id | Unique article ID |
| topic_query | AI-normalized search query |
| url | Source URL |
| domain | Source domain |
| title | Article title |
| text | Full scraped text |
| word_count | Number of words |
| scraped_at | Timestamp |
| sentiment_label | POSITIVE / NEGATIVE / NEUTRAL |
| sentiment_score | VADER compound score (-1 to +1) |
| topic_cluster_id | Numeric cluster ID |
| topic_label | Human-readable topic label |

## Troubleshooting
- If DuckDuckGo fails: normal, other sources pick up
- If only 0 links found: try a different topic keyword
- Large datasets (500+ articles) take 10–30 min due to polite crawl delays
