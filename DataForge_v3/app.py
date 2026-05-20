"""
DataForge v3.0 — Deep Web Crawler & Dataset Generation Platform
- Scrapes TEXT + IMAGES + METADATA from every page
- Follows internal links recursively (deep crawl)
- Saves images to disk, URLs in CSV
- NLP: sentiment + topic clustering
- Run: python app.py → http://localhost:5000
"""

import os, re, csv, json, time, threading, hashlib
import feedparser, requests, pandas as pd, numpy as np, warnings
from datetime import datetime
from collections import Counter, deque
from urllib.parse import urlparse, urlunparse, parse_qs, urlencode, quote_plus, urljoin
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
import queue, uuid, tempfile

warnings.filterwarnings("ignore")

# ── Optional imports ──
try:
    from ddgs import DDGS
    DDGS_AVAILABLE = True
except: DDGS_AVAILABLE = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
    _sia = SentimentIntensityAnalyzer()
except: VADER_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except: SKLEARN_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except: BS4_AVAILABLE = False

try:
    from newspaper import Article as NewspaperArticle
    NEWSPAPER_AVAILABLE = True
except: NEWSPAPER_AVAILABLE = False

# ── Flask app ──
app = Flask(__name__)
JOBS = {}
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
}

IMAGE_EXTS = {".jpg",".jpeg",".png",".gif",".webp",".svg",".bmp",".tiff",".ico"}
SKIP_DOMAINS = {"twitter.com","facebook.com","instagram.com","youtube.com",
                "tiktok.com","linkedin.com","accounts.google.com"}

# ─────────────────────────────────────────────────────────
#  URL UTILS
# ─────────────────────────────────────────────────────────
def normalize_url(url):
    try:
        p = urlparse(url)
        noise = {"utm_source","utm_medium","utm_campaign","utm_content",
                 "utm_term","fbclid","gclid","ref","source","via"}
        qs = {k:v for k,v in parse_qs(p.query).items() if k not in noise}
        return urlunparse((p.scheme,p.netloc,p.path,p.params,urlencode(qs,doseq=True),"")).rstrip("/")
    except: return url

def is_valid_url(url):
    if not url or not url.startswith("http"): return False
    try:
        p = urlparse(url)
        if any(d in p.netloc for d in SKIP_DOMAINS): return False
        return True
    except: return False

def is_image_url(url):
    try:
        ext = os.path.splitext(urlparse(url).path)[1].lower()
        return ext in IMAGE_EXTS
    except: return False

def same_domain(url1, url2):
    try:
        return urlparse(url1).netloc == urlparse(url2).netloc
    except: return False

def decode_google_news_url(url):
    if "news.google.com/rss/articles/" not in url: return url
    try:
        import base64
        encoded = url.split("/articles/")[-1].split("?")[0]
        encoded += "=" * (4 - len(encoded) % 4)
        decoded = base64.urlsafe_b64decode(encoded)
        start = decoded.find(b"http")
        if start == -1: return url
        url_bytes = decoded[start:]
        end = next((i for i,b in enumerate(url_bytes) if b<32 or b>126), len(url_bytes))
        return url_bytes[:end].decode("utf-8", errors="ignore")
    except: return url

def normalize_topic(topic):
    topic = topic.strip()
    filler = re.compile(
        r"^(tell me about|what is|what are|explain|give me|search for|"
        r"find articles on|articles about|news about|information on|"
        r"i want to know about|show me)\s+", re.IGNORECASE)
    topic = filler.sub("", topic)
    return re.sub(r"[?.!]+$","",topic).strip()

# ─────────────────────────────────────────────────────────
#  LINK DISCOVERY (7 sources)
# ─────────────────────────────────────────────────────────
def _search_ddgs(topic, max_results=200):
    if not DDGS_AVAILABLE: return []
    urls = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(f"{topic} news article", max_results=max_results, safesearch="off"):
                url = r.get("href","") or r.get("url","")
                if is_valid_url(url): urls.append(normalize_url(url))
    except: pass
    return urls

def _search_google_news(topic, max_results=200):
    urls = []
    try:
        feed = feedparser.parse(f"https://news.google.com/rss/search?q={quote_plus(topic)}&hl=en-US&gl=US&ceid=US:en")
        for e in feed.entries[:max_results]:
            url = decode_google_news_url(e.get("link",""))
            if is_valid_url(url): urls.append(normalize_url(url))
    except: pass
    return urls

def _search_gdelt(topic, max_results=200):
    urls = []
    try:
        r = requests.get(f"https://api.gdeltproject.org/api/v2/doc/doc?query={quote_plus(topic)}&mode=artlist&maxrecords={max_results}&format=json&sort=DateDesc", timeout=15, headers=HEADERS)
        for art in r.json().get("articles",[]):
            url = art.get("url","")
            if is_valid_url(url): urls.append(normalize_url(url))
    except: pass
    return urls

def _search_reddit(topic, max_results=50):
    urls = []
    try:
        r = requests.get(f"https://www.reddit.com/search.json?q={quote_plus(topic)}&sort=relevance&limit={max_results}", headers={"User-Agent":"DataForge/3.0"}, timeout=10)
        for post in r.json().get("data",{}).get("children",[]):
            d = post.get("data",{})
            url = d.get("url","")
            if not d.get("is_self",True) and is_valid_url(url): urls.append(normalize_url(url))
    except: pass
    return urls

def _search_hackernews(topic, max_results=50):
    urls = []
    try:
        r = requests.get(f"https://hn.algolia.com/api/v1/search?query={quote_plus(topic)}&tags=story&hitsPerPage={max_results}", headers=HEADERS, timeout=10)
        for hit in r.json().get("hits",[]):
            url = hit.get("url","")
            if is_valid_url(url): urls.append(normalize_url(url))
    except: pass
    return urls

def _search_bing(topic, max_results=100):
    urls = []
    try:
        r = requests.get(f"https://www.bing.com/news/search?q={quote_plus(topic)}&count=50", headers=HEADERS, timeout=12)
        if BS4_AVAILABLE:
            soup = BeautifulSoup(r.text,"lxml")
            for a in soup.select("a.news-card,div.news-card a,.newsitem a,a[data-url],h2 a[href]"):
                url = a.get("data-url") or a.get("href","")
                if url and url.startswith("http") and "bing.com" not in url and is_valid_url(url):
                    urls.append(normalize_url(url))
    except: pass
    return list(dict.fromkeys(urls))[:max_results]

def _search_wikipedia(topic, max_results=30):
    urls = []
    try:
        r = requests.get(f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={quote_plus(topic)}&format=json&srlimit=3", headers=HEADERS, timeout=10)
        results = r.json().get("query",{}).get("search",[])
        if not results: return []
        title = results[0]["title"].replace(" ","_")
        page = requests.get(f"https://en.wikipedia.org/wiki/{quote_plus(title)}", headers=HEADERS, timeout=10)
        if BS4_AVAILABLE:
            soup = BeautifulSoup(page.text,"lxml")
            for a in soup.select(".reflist a.external,#External_links + ul a.external"):
                href = a.get("href","")
                if is_valid_url(href):
                    urls.append(normalize_url(href))
                    if len(urls) >= max_results: break
    except: pass
    return urls

def discover_links(topic, max_links=1000, log_fn=None):
    def log(m):
        if log_fn: log_fn(m)
    clean = normalize_topic(topic)
    log(f"🧠 AI query: \"{clean}\"")
    log(f"🔍 Searching 7 sources for up to {max_links} links...")
    seen, all_urls = set(), []
    def add(urls, name):
        before = len(all_urls)
        for u in urls:
            if u not in seen:
                seen.add(u); all_urls.append(u)
        log(f"  ✓ {name}: +{len(all_urls)-before} ({len(all_urls)} total)")
    add(_search_ddgs(clean, min(max_links,200)), "DuckDuckGo")
    add(_search_google_news(clean, min(max_links,200)), "Google News RSS")
    add(_search_gdelt(clean, min(max_links,200)), "GDELT")
    add(_search_reddit(clean, 50), "Reddit")
    add(_search_hackernews(clean, 50), "Hacker News")
    add(_search_bing(clean, 100), "Bing News")
    add(_search_wikipedia(clean, 30), "Wikipedia")
    final = all_urls[:max_links]
    log(f"✅ {len(final)} unique links found")
    return final, clean

# ─────────────────────────────────────────────────────────
#  DEEP CRAWLER — follows internal links recursively
# ─────────────────────────────────────────────────────────
def deep_crawl_site(start_url, max_pages=50, images_dir=None, log_fn=None, visited_global=None):
    """
    Starting from start_url, crawl all internal pages.
    Returns list of dicts: {url, title, text, images: [{url, filename, alt}], links_found}
    """
    def log(m):
        if log_fn: log_fn(m)

    results = []
    visited = visited_global if visited_global is not None else set()
    queue_urls = deque([start_url])
    base_domain = urlparse(start_url).netloc
    pages_done = 0

    while queue_urls and pages_done < max_pages:
        url = queue_urls.popleft()
        if url in visited: continue
        visited.add(url)

        try:
            resp = requests.get(url, timeout=12, headers=HEADERS)
            if "text/html" not in resp.headers.get("content-type",""):
                continue
            resp.raise_for_status()
        except: continue

        if not BS4_AVAILABLE: continue
        soup = BeautifulSoup(resp.text, "lxml")

        # ── Extract title ──
        title = ""
        if soup.title: title = soup.title.string or ""
        title = title.strip()

        # ── Extract all text ──
        for tag in soup(["script","style","nav","footer","header","aside","noscript"]):
            tag.decompose()
        paragraphs = [p.get_text(separator=" ").strip() for p in soup.find_all(["p","h1","h2","h3","h4","article","section","li"])]
        text = " ".join(p for p in paragraphs if len(p) > 20)

        # ── Extract ALL images ──
        images = []
        for img in soup.find_all("img"):
            src = img.get("src") or img.get("data-src") or img.get("data-lazy-src") or ""
            if not src: continue
            # Make absolute URL
            img_url = urljoin(url, src)
            if not img_url.startswith("http"): continue
            alt = img.get("alt","").strip()
            filename = ""

            # Download image if images_dir provided
            if images_dir:
                try:
                    img_resp = requests.get(img_url, timeout=8, headers=HEADERS, stream=True)
                    img_resp.raise_for_status()
                    content_type = img_resp.headers.get("content-type","")
                    # Determine extension
                    ext_map = {"jpeg":".jpg","jpg":".jpg","png":".png","gif":".gif",
                               "webp":".webp","svg+xml":".svg","bmp":".bmp"}
                    ext = ".jpg"
                    for k,v in ext_map.items():
                        if k in content_type: ext = v; break
                    # Also try from URL
                    url_ext = os.path.splitext(urlparse(img_url).path)[1].lower()
                    if url_ext in IMAGE_EXTS: ext = url_ext
                    # Hash-based filename to avoid duplicates
                    img_hash = hashlib.md5(img_url.encode()).hexdigest()[:12]
                    filename = f"img_{img_hash}{ext}"
                    img_path = os.path.join(images_dir, filename)
                    if not os.path.exists(img_path):
                        with open(img_path, "wb") as f:
                            for chunk in img_resp.iter_content(8192):
                                f.write(chunk)
                except: filename = ""

            images.append({"url": img_url, "filename": filename, "alt": alt})

        # ── Find internal links to follow ──
        links_found = []
        for a in soup.find_all("a", href=True):
            href = a.get("href","").strip()
            if not href or href.startswith("#") or href.startswith("mailto:"): continue
            full_url = urljoin(url, href)
            full_url = normalize_url(full_url)
            if not is_valid_url(full_url): continue
            # Only follow same domain
            if urlparse(full_url).netloc == base_domain and full_url not in visited:
                queue_urls.append(full_url)
                links_found.append(full_url)

        if len(text) > 100 or images:
            results.append({
                "url": url,
                "title": title,
                "text": text,
                "images": images,
                "internal_links_found": len(links_found),
            })
            pages_done += 1
            log(f"    🕷️ [{pages_done}/{max_pages}] {base_domain} — {len(text.split())} words, {len(images)} images")

    return results

# ─────────────────────────────────────────────────────────
#  NLP
# ─────────────────────────────────────────────────────────
def analyze_sentiment(text):
    if not VADER_AVAILABLE: return "NEUTRAL",0.0,0.0,0.0,0.0
    s = _sia.polarity_scores(text)
    c = s["compound"]
    label = "POSITIVE" if c>=0.05 else ("NEGATIVE" if c<=-0.05 else "NEUTRAL")
    return label,round(c,4),round(s["pos"],4),round(s["neg"],4),round(s["neu"],4)

def cluster_topics(texts, n_clusters=5):
    if not SKLEARN_AVAILABLE or len(texts) < max(2, n_clusters):
        return [0]*len(texts), {i:f"cluster_{i}" for i in range(n_clusters)}
    try:
        vec = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1,2))
        X = vec.fit_transform(texts)
        k = min(n_clusters, len(texts))
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        terms = vec.get_feature_names_out()
        cluster_names = {i:"_".join([terms[j] for j in c.argsort()[-3:][::-1]]) for i,c in enumerate(km.cluster_centers_)}
        return labels.tolist(), cluster_names
    except: return [0]*len(texts), {}

# ─────────────────────────────────────────────────────────
#  SIZE PRESETS
# ─────────────────────────────────────────────────────────
SIZE_PRESETS = {
    "small":     {"max_links": 20,   "max_depth": 5,  "label": "~20 sites × 5 pages",   "est": "~50 MB"},
    "medium":    {"max_links": 50,   "max_depth": 20, "label": "~50 sites × 20 pages",  "est": "~500 MB"},
    "large":     {"max_links": 100,  "max_depth": 50, "label": "~100 sites × 50 pages", "est": "~2–5 GB"},
    "xl":        {"max_links": 200,  "max_depth": 100,"label": "~200 sites × 100 pages","est": "~5–10 GB"},
    "unlimited": {"max_links": 1000, "max_depth": 200,"label": "No limit",               "est": "10+ GB"},
}

# ─────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────────────────
def run_pipeline(job_id, topic, preset, num_clusters, delay, scrape_images):
    job = JOBS[job_id]
    logs = job["logs"]

    def log(msg):
        logs.append({"ts": datetime.now().strftime("%H:%M:%S"), "msg": msg})
        job["last_update"] = time.time()

    try:
        cfg = SIZE_PRESETS.get(preset, SIZE_PRESETS["medium"])
        max_links = cfg["max_links"]
        max_depth = cfg["max_depth"]

        job["status"] = "running"
        log("🚀 DataForge v3.0 Deep Crawler started")
        log(f"📋 Topic: '{topic}' | Sites: {max_links} | Depth: {max_depth} pages/site | Images: {scrape_images}")

        # ── Create job output folder ──
        safe_topic = re.sub(r"[^a-zA-Z0-9_]","_", normalize_topic(topic))[:30]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_folder = os.path.join(OUTPUT_DIR, f"{safe_topic}_{ts}")
        os.makedirs(job_folder, exist_ok=True)

        images_dir = None
        if scrape_images:
            images_dir = os.path.join(job_folder, "images")
            os.makedirs(images_dir, exist_ok=True)
            log(f"📁 Images will be saved to: images/ folder")

        # ── Step 1: Discover seed URLs ──
        seed_urls, clean_topic = discover_links(topic, max_links=max_links, log_fn=log)
        job["total_links"] = len(seed_urls)

        if not seed_urls:
            log("❌ No links found. Try a different topic.")
            job["status"] = "error"
            return

        # ── Step 2: Deep crawl each site ──
        log(f"🕷️ Deep crawling {len(seed_urls)} sites (up to {max_depth} pages each)...")
        all_rows = []
        all_image_rows = []
        visited_global = set()
        total_pages = 0
        total_images = 0
        size_bytes = 0

        for site_idx, seed_url in enumerate(seed_urls):
            log(f"🌐 [{site_idx+1}/{len(seed_urls)}] Crawling: {urlparse(seed_url).netloc}")
            try:
                pages = deep_crawl_site(
                    seed_url,
                    max_pages=max_depth,
                    images_dir=images_dir,
                    log_fn=log,
                    visited_global=visited_global
                )

                for page in pages:
                    text = page["text"]
                    if len(text) < 100: continue

                    s_label,s_score,s_pos,s_neg,s_neu = analyze_sentiment(text)

                    row = {
                        "id": len(all_rows)+1,
                        "topic_query": clean_topic,
                        "site_url": seed_url,
                        "page_url": page["url"],
                        "domain": urlparse(page["url"]).netloc,
                        "title": page["title"],
                        "text": text,
                        "word_count": len(text.split()),
                        "char_count": len(text),
                        "internal_links_found": page["internal_links_found"],
                        "image_count": len(page["images"]),
                        "scraped_at": datetime.now().isoformat(),
                        "sentiment_label": s_label,
                        "sentiment_score": s_score,
                        "sentiment_pos": s_pos,
                        "sentiment_neg": s_neg,
                        "sentiment_neu": s_neu,
                        "topic_cluster_id": 0,
                        "topic_label": "",
                    }
                    all_rows.append(row)
                    size_bytes += len(text.encode("utf-8"))
                    total_pages += 1

                    # Image rows
                    for img in page["images"]:
                        all_image_rows.append({
                            "page_id": len(all_rows),
                            "page_url": page["url"],
                            "image_url": img["url"],
                            "image_filename": img["filename"],
                            "alt_text": img["alt"],
                            "domain": urlparse(page["url"]).netloc,
                        })
                        total_images += 1

                size_mb = size_bytes / (1024*1024)
                log(f"  ✅ {len(pages)} pages | {total_pages} total pages | {total_images} images | {size_mb:.1f} MB text")
                job["scraped"] = total_pages
                job["progress"] = round((site_idx+1)/len(seed_urls)*85)

            except Exception as e:
                log(f"  ⚠️ Failed: {str(e)[:60]}")

            time.sleep(delay)

        if not all_rows:
            log("❌ No content scraped.")
            job["status"] = "error"
            return

        # ── Step 3: Topic clustering ──
        log(f"🧩 Clustering {len(all_rows)} pages into {num_clusters} topics...")
        texts = [r["text"] for r in all_rows]
        cluster_ids, cluster_names = cluster_topics(texts, n_clusters=num_clusters)
        for i,row in enumerate(all_rows):
            row["topic_cluster_id"] = cluster_ids[i]
            row["topic_label"] = cluster_names.get(cluster_ids[i], f"cluster_{cluster_ids[i]}")

        job["progress"] = 90

        # ── Step 4: Save text CSV ──
        text_csv = os.path.join(job_folder, "text_dataset.csv")
        pd.DataFrame(all_rows).to_csv(text_csv, index=False)
        text_size_mb = os.path.getsize(text_csv)/(1024*1024)
        log(f"💾 Text dataset saved: text_dataset.csv ({text_size_mb:.2f} MB, {len(all_rows)} pages)")

        # ── Step 5: Save image metadata CSV ──
        image_csv = ""
        if all_image_rows:
            image_csv = os.path.join(job_folder, "image_dataset.csv")
            pd.DataFrame(all_image_rows).to_csv(image_csv, index=False)
            img_size_mb = os.path.getsize(image_csv)/(1024*1024)
            log(f"🖼️ Image dataset saved: image_dataset.csv ({img_size_mb:.2f} MB, {len(all_image_rows)} images)")

        # ── Step 6: ZIP everything ──
        log("📦 Zipping all outputs...")
        import zipfile
        zip_filename = f"{safe_topic}_{ts}_dataset.zip"
        zip_path = os.path.join(OUTPUT_DIR, zip_filename)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(job_folder):
                for file in files:
                    filepath = os.path.join(root, file)
                    arcname = os.path.relpath(filepath, OUTPUT_DIR)
                    zf.write(filepath, arcname)
        zip_size_mb = os.path.getsize(zip_path)/(1024*1024)

        df = pd.DataFrame(all_rows)
        job["status"] = "done"
        job["filename"] = zip_filename
        job["filepath"] = zip_path
        job["text_csv"] = text_csv
        job["image_csv"] = image_csv
        job["progress"] = 100
        job["stats"] = {
            "pages": len(all_rows),
            "images": total_images,
            "words": int(df["word_count"].sum()),
            "size_mb": round(text_size_mb, 2),
            "zip_mb": round(zip_size_mb, 2),
            "sentiment_pos": int((df["sentiment_label"]=="POSITIVE").sum()),
            "sentiment_neg": int((df["sentiment_label"]=="NEGATIVE").sum()),
            "sentiment_neu": int((df["sentiment_label"]=="NEUTRAL").sum()),
            "top_domains": df["domain"].value_counts().head(5).to_dict(),
        }
        log(f"✅ {len(all_rows)} pages | {total_images} images | {text_size_mb:.2f} MB text | ZIP: {zip_size_mb:.2f} MB")
        log("🎉 Pipeline complete! Download your dataset below.")

    except Exception as e:
        import traceback
        log(f"❌ Error: {str(e)}")
        log(traceback.format_exc()[:300])
        job["status"] = "error"

# ─────────────────────────────────────────────────────────
#  FLASK ROUTES
# ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/start", methods=["POST"])
def start_job():
    data = request.json
    topic = data.get("topic","").strip()
    if not topic: return jsonify({"error":"Topic required"}),400
    preset = data.get("size_preset","medium")
    num_clusters = int(data.get("num_clusters",5))
    delay = float(data.get("delay",0.3))
    mode = data.get("mode", "text")
    scrape_images = (mode == "image") or bool(data.get("scrape_images", False))
    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {
        "status":"starting","logs":[],"progress":0,
        "scraped":0,"total_links":0,"filename":None,
        "filepath":None,"stats":None,"last_update":time.time()
    }
    threading.Thread(target=run_pipeline,
        args=(job_id,topic,preset,num_clusters,delay,scrape_images),
        daemon=True).start()
    return jsonify({"job_id":job_id})

@app.route("/api/status/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    if not job: return jsonify({"error":"Not found"}),404
    return jsonify({
        "status":job["status"],"progress":job["progress"],
        "scraped":job["scraped"],"total_links":job["total_links"],
        "logs":job["logs"][-80:],"filename":job["filename"],"stats":job["stats"]
    })

@app.route("/api/download/<job_id>")
def download(job_id):
    job = JOBS.get(job_id)
    if not job or not job.get("filepath"): return jsonify({"error":"Not ready"}),404
    return send_file(job["filepath"], as_attachment=True,
                     download_name=job["filename"], mimetype="application/zip")

@app.route("/api/presets")
def presets():
    return jsonify(SIZE_PRESETS)

if __name__ == "__main__":
    print("="*55)
    print("  DataForge v3.0 — Deep Crawler")
    print("  http://localhost:5000")
    print("="*55)
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
