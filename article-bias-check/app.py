import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
import re
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import threading
import time
import json
import os
from datetime import datetime
import logging

# --- SCRAPER CODE (Integrated from your original scraper) ---
import requests
from urllib.parse import urljoin, urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import trafilatura
import random

# --- CONFIGURATION ---
SCRAPER_CONFIG = {
    "ARTICLES_PER_SOURCE": 150,
    "MAX_WORKERS": 25,
    "MIN_ARTICLE_LENGTH": 1500,
    "REQUEST_TIMEOUT": 30,
    "OUTPUT_FILE": "scraped_articles.csv",  # Changed to CSV to match your analysis code
    "USER_AGENTS": [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_3) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15'
    ],
    "NEWS_SOURCES": {
        'left': [
            'https://www.alternet.org',
            'https://www.democracynow.org',
            'https://www.theguardian.com/us',
            'https://www.huffpost.com',
            'https://www.jacobinmag.com',
            'https://www.motherjones.com',
            'https://www.msnbc.com',
            'https://www.thenation.com',
            'https://www.slate.com',
            'https://www.vox.com'
        ],
        'right': [
            'https://www.breitbart.com',
            'https://www.dailycaller.com',
            'https://www.dailywire.com',
            'https://www.theepochtimes.com',
            'https://www.foxnews.com',
            'https://www.thegatewaypundit.com',
            'https://www.nationalreview.com',
            'https://www.washingtonexaminer.com',
            'https://www.washingtontimes.com',
            'https://www.theblaze.com'
        ]
    },
    "BLOCKED_DOMAINS": {
        'facebook.com', 'twitter.com', 'youtube.com', 'instagram.com',
        'apple.com', 'google.com', 'amazon.com', 'microsoft.com', 'spotify.com'
    }
}

# --- SCRAPER HELPER FUNCTIONS ---
def sanitize_text(text):
    """Aggressively cleans text to prevent file corruption and improve model training."""
    if not isinstance(text, str):
        return text
    text = text.lower()
    text = re.sub(r'[\n\r\t]+', ' ', text)
    text = re.sub(r'[^\x20-\x7E]', '', text)
    return text

def process_article(session, url, bias, source):
    """Downloads, extracts, and processes a single article."""
    try:
        time.sleep(random.uniform(0.2, 0.5))
        headers = {'User-Agent': random.choice(SCRAPER_CONFIG['USER_AGENTS'])}
        with session.get(url, timeout=SCRAPER_CONFIG["REQUEST_TIMEOUT"], headers=headers) as response:
            response.raise_for_status()
            downloaded_html = response.text

        if not downloaded_html:
            return None

        content = trafilatura.extract(
            downloaded_html, include_comments=False, include_tables=False, no_fallback=True
        )
        
        if content and len(content) >= SCRAPER_CONFIG["MIN_ARTICLE_LENGTH"]:
            metadata = trafilatura.extract_metadata(downloaded_html)
            title = metadata.title if metadata else "No Title Found"
            date = metadata.date if metadata else datetime.now().strftime("%Y-%m-%d")
            
            clean_title = sanitize_text(title)
            clean_content = sanitize_text(content)

            logging.info(f"SUCCESS: Scraped '{clean_title}' from {source}")
            return {
                "title": clean_title, 
                "content": clean_content, 
                "url": url, 
                "source": source, 
                "bias": bias, 
                "date": date,
                "meaningful_phrase": clean_title  # For compatibility with your analysis code
            }

    except requests.RequestException as e:
        logging.debug(f"Network error processing article {url}: {e}")
    except Exception as e:
        logging.error(f"General error processing article {url}: {e}")
    return None

def scrape_source(session, source_url, bias):
    """Scrapes a source for article links and processes them."""
    logging.info(f"Processing source: {source_url}")
    try:
        headers = {'User-Agent': random.choice(SCRAPER_CONFIG['USER_AGENTS'])}
        with session.get(source_url, timeout=SCRAPER_CONFIG["REQUEST_TIMEOUT"], headers=headers) as response:
            response.raise_for_status()
            homepage_html = response.text
    except requests.RequestException as e:
        logging.warning(f"Could not fetch homepage for {source_url}: {e}")
        return []

    soup = BeautifulSoup(homepage_html, 'lxml')
    all_links = [a.get('href') for a in soup.find_all('a', href=True)]
    
    article_urls = set()
    source_domain = urlparse(source_url).netloc.replace('www.', '')

    for link in all_links:
        if not link:
            continue
        
        full_url = urljoin(source_url, link)
        domain = urlparse(full_url).netloc.replace('www.', '')

        if source_domain != domain or domain in SCRAPER_CONFIG["BLOCKED_DOMAINS"]:
            continue
        
        is_article_pattern = re.search(r'/\d{4}/|/story/|/article/|/news/|/[a-zA-Z0-9-]+.html', full_url)
        if is_article_pattern:
            article_urls.add(full_url)

    logging.info(f"Found {len(article_urls)} potential articles from {source_url}. Processing up to {SCRAPER_CONFIG['ARTICLES_PER_SOURCE']}.")

    results = []
    with ThreadPoolExecutor(max_workers=SCRAPER_CONFIG["MAX_WORKERS"]) as executor:
        future_to_url = {executor.submit(process_article, session, url, bias, source_url): url for url in list(article_urls)[:SCRAPER_CONFIG["ARTICLES_PER_SOURCE"]]}
        for future in as_completed(future_to_url):
            result = future.result()
            if result:
                results.append(result)
    return results

def run_scraper():
    """Main function to run the scraper and create a BALANCED dataset."""
    start_time = time.time()
    all_articles = []

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=100, pool_maxsize=100)
    session.mount('http://', adapter)
    session.mount('https://', adapter)

    try:
        with ThreadPoolExecutor(max_workers=len(SCRAPER_CONFIG["NEWS_SOURCES"]['left']) + len(SCRAPER_CONFIG["NEWS_SOURCES"]['right'])) as executor:
            futures = {executor.submit(scrape_source, session, source, bias) for bias, sources in SCRAPER_CONFIG["NEWS_SOURCES"].items() for source in sources}
            for future in as_completed(futures):
                try:
                    all_articles.extend(future.result())
                except Exception as e:
                    logging.error(f"A source scraping task failed: {e}")
    finally:
        session.close()

    if not all_articles:
        logging.error("Scraping failed. No articles were collected.")
        return False

    df = pd.DataFrame(all_articles)
    df.drop_duplicates(subset=['url'], inplace=True)
    df.dropna(subset=['content'], inplace=True)

    logging.info(f"Collected {len(df)} unique articles before balancing.")
    logging.info(f"Initial political distribution:\n{df['bias'].value_counts()}")

    value_counts = df['bias'].value_counts()
    if 'left' not in value_counts or 'right' not in value_counts or value_counts.min() == 0:
        logging.warning("Could not balance dataset, one category has zero articles.")
        df_balanced = df
    else:
        min_count = value_counts.min()
        logging.info(f"Balancing dataset to {min_count} articles per bias.")
        df_balanced = pd.concat([
            df[df['bias'] == 'left'].sample(n=min_count, random_state=42),
            df[df['bias'] == 'right'].sample(n=min_count, random_state=42)
        ]).sample(frac=1, random_state=42).reset_index(drop=True)

    if not df_balanced.empty:
        # Add outlet column for compatibility with your analysis code
        df_balanced['outlet'] = df_balanced['source'].apply(lambda x: urlparse(x).netloc)
        df_balanced.to_csv(SCRAPER_CONFIG["OUTPUT_FILE"], index=False)
        logging.info(f"Successfully saved {len(df_balanced)} BALANCED articles to {SCRAPER_CONFIG['OUTPUT_FILE']}")
        logging.info(f"Final political distribution:\n{df_balanced['bias'].value_counts()}")
        return True
    else:
        logging.warning("Final dataframe is empty. No data saved.")
        return False

# --- ANALYSIS CODE (Your original code) ---

# Global variables to track scraping status
scraping_status = {
    "is_running": False,
    "start_time": None,
    "end_time": None,
    "articles_collected": 0,
    "current_source": "",
    "progress": 0,
    "error": None,
    "sources_completed": 0,
    "total_sources": len(SCRAPER_CONFIG["NEWS_SOURCES"]['left']) + len(SCRAPER_CONFIG["NEWS_SOURCES"]['right'])
}

# Function to update scraping progress
def update_progress(source, articles_collected):
    scraping_status["current_source"] = source
    scraping_status["articles_collected"] = articles_collected
    scraping_status["sources_completed"] += 1
    scraping_status["progress"] = int((scraping_status["sources_completed"] / scraping_status["total_sources"]) * 100)

# Function to run scraper in a thread
def run_scraper_thread():
    global scraping_status
    
    try:
        # Reset status
        scraping_status = {
            "is_running": True,
            "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": None,
            "articles_collected": 0,
            "current_source": "",
            "progress": 0,
            "error": None,
            "sources_completed": 0,
            "total_sources": len(SCRAPER_CONFIG["NEWS_SOURCES"]['left']) + len(SCRAPER_CONFIG["NEWS_SOURCES"]['right'])
        }
        
        # Run the scraper
        success = run_scraper()
        
        # Update status when done
        scraping_status["is_running"] = False
        scraping_status["end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        scraping_status["progress"] = 100
        
        # Count articles in the output file
        if os.path.exists(SCRAPER_CONFIG["OUTPUT_FILE"]):
            with open(SCRAPER_CONFIG["OUTPUT_FILE"], 'r', encoding='utf-8') as f:
                scraping_status["articles_collected"] = sum(1 for line in f) - 1  # Subtract header
        
        # Reload data for analysis if scraping was successful
        if success:
            load_data_for_analysis()
        
    except Exception as e:
        scraping_status["is_running"] = False
        scraping_status["error"] = str(e)
        logging.error(f"Scraping error: {e}")

# Load data for analysis
def load_data_for_analysis():
    global df, all_phrases_vec, vectorizer, clf
    
    print("Loading data and training model...")
    
    # Load and prepare data
    df = pd.read_csv(SCRAPER_CONFIG["OUTPUT_FILE"])
    df = df[['meaningful_phrase', 'bias', 'outlet', 'url']].dropna()
    df = df[df['meaningful_phrase'].str.strip().astype(bool)]
    df['label'] = df['bias'].map({'left': 0, 'right': 1}).dropna() # Drop rows where bias is not 'left' or 'right'
    df = df.dropna(subset=['label']) # Ensure no NaN labels
    df['label'] = df['label'].astype(int)

    # Use TF-IDF for better semantic similarity
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        stop_words='english',
        min_df=2,
        max_features=10000
    )
    all_phrases_vec = vectorizer.fit_transform(df['meaningful_phrase'])

    # Train classifier
    clf = LogisticRegression(max_iter=1000).fit(all_phrases_vec, df['label'])

    print("Model ready.")

# --- UTILITY FUNCTIONS (Your original functions) ---

def predict_bias(text: str):
    vec = vectorizer.transform([text])
    prob_right = clf.predict_proba(vec)[0][1]
    label = 'right' if prob_right >= 0.5 else 'left'
    confidence = prob_right if label == 'right' else 1 - prob_right
    return label, confidence

def extract_key_terms(text):
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    common_words = {'this', 'that', 'with', 'have', 'will', 'from', 'they', 'been', 'said', 'each', 'which', 'their', 'time', 'would', 'there', 'could', 'other'}
    return [w for w in words if w not in common_words]

def get_most_relevant_articles(input_text, df, vectorizer, all_phrases_vec):
    input_vec = vectorizer.transform([input_text])
    base_similarities = cosine_similarity(input_vec, all_phrases_vec).flatten()
    
    key_terms = extract_key_terms(input_text)
    
    boosted_similarities = base_similarities.copy()
    for i, phrase in enumerate(df['meaningful_phrase']):
        term_matches = sum(1 for term in key_terms if term in phrase.lower())
        if term_matches > 0:
            boosted_similarities[i] += 0.3 * term_matches
    
    df['similarity'] = boosted_similarities
    
    results = {}
    for bias in ['left', 'right']:
        bias_df = df[df['bias'] == bias].copy()
        if not bias_df.empty:
            best_match = bias_df.nlargest(1, 'similarity').iloc[0]
            results[bias] = {
                'outlet': best_match['outlet'],
                'url': best_match['url'],
                'meaningful_phrase': best_match['meaningful_phrase'],
                'similarity': best_match['similarity']
            }
    return results

# --- FLASK APP SETUP ---

app = Flask(__name__)
CORS(app)  # This enables communication from the frontend

# Initialize data for analysis
df = None
all_phrases_vec = None
vectorizer = None
clf = None

# Try to load existing data if available
if os.path.exists(SCRAPER_CONFIG["OUTPUT_FILE"]):
    load_data_for_analysis()

@app.route('/')
def home():
    """Serves the main HTML page."""
    return render_template('index.html', 
                         sources=SCRAPER_CONFIG["NEWS_SOURCES"],
                         config=SCRAPER_CONFIG)

@app.route('/analyze', methods=['POST'])
def analyze():
    """The main API endpoint for text analysis."""
    if df is None:
        return jsonify({'error': 'No data available for analysis. Please run the scraper first.'}), 500
        
    try:
        data = request.get_json()
        input_text = data['text']

        if not input_text or not input_text.strip():
            return jsonify({'error': 'Input text cannot be empty.'}), 400

        # Get bias prediction
        label, confidence = predict_bias(input_text)
        
        # Get contrasting articles
        articles = get_most_relevant_articles(input_text, df, vectorizer, all_phrases_vec)

        # Prepare the response
        response_data = {
            'prediction': {
                'label': label,
                'confidence': confidence
            },
            'articles': articles
        }
        
        return jsonify(response_data)

    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({'error': 'An internal error occurred.'}), 500

@app.route('/start_scraping', methods=['POST'])
def start_scraping():
    """API endpoint to start the scraping process."""
    global scraping_status
    
    if scraping_status["is_running"]:
        return jsonify({"status": "error", "message": "Scraping is already in progress"})
    
    # Get parameters from the request
    data = request.get_json()
    articles_per_source = data.get('articles_per_source', SCRAPER_CONFIG["ARTICLES_PER_SOURCE"])
    min_article_length = data.get('min_article_length', SCRAPER_CONFIG["MIN_ARTICLE_LENGTH"])
    
    # Update config with user parameters
    SCRAPER_CONFIG["ARTICLES_PER_SOURCE"] = articles_per_source
    SCRAPER_CONFIG["MIN_ARTICLE_LENGTH"] = min_article_length
    
    # Start scraping in a separate thread
    thread = threading.Thread(target=run_scraper_thread)
    thread.daemon = True
    thread.start()
    
    return jsonify({"status": "success", "message": "Scraping started"})

@app.route('/scraping_status')
def get_scraping_status():
    """API endpoint to get the current scraping status."""
    return jsonify(scraping_status)

@app.route('/download_results')
def download_results():
    """API endpoint to download the scraped results."""
    if not os.path.exists(SCRAPER_CONFIG["OUTPUT_FILE"]):
        return jsonify({"status": "error", "message": "No results file found"})
    
    return send_file(
        SCRAPER_CONFIG["OUTPUT_FILE"],
        as_attachment=True,
        download_name=f"news_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

@app.route('/get_config')
def get_config():
    """API endpoint to get the current configuration."""
    return jsonify({
        "articles_per_source": SCRAPER_CONFIG["ARTICLES_PER_SOURCE"],
        "min_article_length": SCRAPER_CONFIG["MIN_ARTICLE_LENGTH"],
        "output_file": SCRAPER_CONFIG["OUTPUT_FILE"],
        "sources": SCRAPER_CONFIG["NEWS_SOURCES"]
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)