# Semantic Search System with Cluster-Aware Semantic Cache

Built for the **Trademarkia AI/ML Engineer Assignment**

---

# Overview

This project implements a **production-inspired semantic search system** designed to retrieve relevant documents based on **semantic meaning rather than keyword matching**.

The system processes natural language queries, converts them into **vector embeddings**, and retrieves semantically related documents using **vector similarity search**.

To improve efficiency, the system introduces a **cluster-aware semantic cache** that identifies **semantically similar queries**, avoiding redundant computation and reducing retrieval latency.

The architecture combines modern machine learning techniques with practical software engineering principles to demonstrate:

- semantic text representation
- vector database retrieval
- probabilistic clustering
- intelligent caching strategies
- clean API design

---

# System Architecture


```
User Query
  │
  ▼
SentenceTransformer Embedding
  │
  ▼
Cluster Identification (Gaussian Mixture Model)
  │
  ▼
Cluster-Aware Semantic Cache
  │
  ├── Cache Hit → Return cached result
  │
  ▼
Vector Search (FAISS)
  │
  ▼
Retrieve Top-k Documents
  │
  ▼
Return Result + Store in Cache
```

---

# Dataset

The system uses the **20 Newsgroups dataset**, a widely used benchmark dataset for text classification and information retrieval research.

Dataset characteristics:

- ~20,000 news documents
- 20 distinct topic categories
- real-world conversational text

Original dataset source:

https://archive.ics.uci.edu/dataset/113/twenty+newsgroups

For reproducibility, the dataset is loaded using the **scikit-learn implementation**:

```python
from sklearn.datasets import fetch_20newsgroups
```

## Dataset Preprocessing

The raw dataset contains several components that introduce noise and reduce embedding quality.

These include:

- Email headers
- Quoted replies
- Signature blocks

To improve semantic representation, the following elements were removed:

- Headers
- Footers
- Quoted replies

Cleaning these components ensures that embeddings focus only on **semantic content rather than metadata**.

Additional preprocessing includes:

- text normalization
- whitespace cleanup
- removal of empty documents

---

## Embedding Pipeline

Each document is transformed into a **dense vector representation** using a pre-trained transformer model.

###  Embedding Model Used

all-MiniLM-L6-v2

This model is part of the **SentenceTransformers** library and produces **384-dimensional embeddings**.

### Why This Model?

The model was chosen for several practical reasons:

- lightweight architecture
- fast inference
- strong semantic similarity performance
- widely adopted in production semantic search systems

The embeddings allow the system to represent documents in a **high-dimensional semantic space where similar documents appear closer together**.

---

## Vector Database

The project uses **FAISS (Facebook AI Similarity Search)** as the vector retrieval engine.

FAISS is optimized for **high-performance similarity search in dense vector spaces**.

### Benefits of FAISS

- extremely fast nearest-neighbor search
- optimized C++ backend
- efficient memory usage
- widely used in industry-scale retrieval systems

The embeddings are stored in a FAISS index, allowing retrieval of the **top-k most semantically similar documents**.

---

## Probabilistic Topic Clustering

Real-world text often belongs to **multiple overlapping topics**.

For example, a document discussing **politics and firearms regulation** may not fit into a single rigid category.

To capture this overlap, the system uses **Gaussian Mixture Models (GMM)** for clustering.

### Why Gaussian Mixture Models?

Gaussian Mixture Models provide **soft clustering**, meaning that each document receives a **probability distribution across clusters**.

Instead of assigning a document to a single cluster, the model computes how strongly the document belongs to multiple clusters.

### Example Distribution

Document Example

Politics → 0.62

Firearms → 0.28

General Discussion → 0.10


This probabilistic representation better reflects **semantic ambiguity in natural language**.

---

## Cluster Configuration

The system uses **10 clusters**.

This value was chosen to balance:

- topic granularity
- computational efficiency
- cluster interpretability

Using fewer clusters helps capture **broader thematic groups**, which improves cache organization and retrieval efficiency.

---

## Semantic Cache

Traditional caching systems rely on **exact query matching**, which is ineffective for natural language queries.

### Example

Query 1: "gun control laws"

Query 2: "firearm legislation"


Although these queries express the same intent, a traditional cache would treat them as different.

This system introduces a **semantic cache that compares query embeddings instead of raw text**.

---

## Cache Design

Each cache entry stores the following information:

```json
{
 "query": "...",
 "embedding": "...",
 "result": "...",
 "cluster": 3
}
```

This structure allows the system to efficiently match new queries against previously cached ones.

---

## Cluster-Aware Cache Lookup

To improve scalability, cache entries are organized by cluster.

Instead of searching the entire cache, the system only checks entries within the **relevant cluster**.

### Structure Example

cluster_1 → [query1, query2]

cluster_3 → [query3, query4, query5]


This dramatically reduces cache lookup time as the system grows.

---

## Similarity Threshold

The semantic cache uses **cosine similarity** to compare query embeddings.

A threshold of **0.7** is used.

### Threshold Trade-offs

**Lower threshold**

- increases cache hits
- higher risk of incorrect matches

**Higher threshold**

- more accurate matches
- fewer cache hits

A value of **0.7 provides a practical balance between accuracy and efficiency**.

---

# FastAPI Service

The system is exposed through a **FastAPI REST service**, allowing real-time interaction.

FastAPI was chosen because it provides:

- high performance
- automatic API documentation
- simple development workflow

---

# API Endpoints

## POST `/query`

Submits a semantic search query.

### Request

```json
{
 "query": "machine learning algorithms"
}
```

### Response 

{
 "query": "...",
 "cache_hit": true,
 "matched_query": "...",
 "similarity_score": 0.91,
 "result": "...",
 "dominant_cluster": 3
}

### Behaviour

Query is embedded

Cluster is determined

Cache lookup is performed

If miss → FAISS search

Result stored in cache

## GET `/cache/stats`

Returns statistics describing cache performance.

### Example Response

```json
{
 "total_entries": 42,
 "hit_count": 17,
 "miss_count": 25,
 "hit_rate": 0.405
}
```

## DELETE `/cache`

Clears the semantic cache and resets statistics.

### Example Request

```http
DELETE /cache
```

### Response

{
  "message": "Cache cleared successfully",
  "total_entries": 0,
  "hit_count": 0,
  "miss_count": 0
}

# Running the Project

## 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/semantic-search-system
cd semantic-search-system
```

## 2. Create Virtual Environment

```bash
python -m venv venv
```

### Activate the Environment

**Windows**

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the API Server

```bash
uvicorn app.main:app
```

### Access API Documentation

```link
http://127.0.0.1:8000/docs
```


FastAPI automatically provides **interactive Swagger documentation** for testing the API endpoints.


## Example Workflow

### Step 1 — Run a query

```http
POST /query
```

### Step 2 — Run the same query again

Result → **cache hit**

### Step 3 — View cache statistics

```http
GET /cache/stats
```

### Step 4 — Clear cache

```http
DELETE /cache
```

## Design Decisions

Several design choices guided the architecture:

- SentenceTransformer embeddings for semantic representation
- FAISS for efficient vector similarity search
- Gaussian Mixture Models for probabilistic clustering
- cluster-aware semantic caching for scalability
- FastAPI for lightweight API deployment

The architecture prioritizes **modularity, efficiency, and clarity**.

---

## Scalability Considerations

The system design supports scaling in several ways:

- FAISS enables efficient retrieval across large vector collections.
- Cluster-aware caching limits search space within the cache.
- Embedding reuse prevents recomputation during repeated queries.

These strategies allow the system to remain efficient even as the corpus grows.

---

## Technologies Used

- Python
- FastAPI
- SentenceTransformers
- FAISS
- Scikit-learn
- NumPy
- Uvicorn

---

## Future Improvements

Potential improvements include:

- distributed vector search infrastructure
- persistent semantic cache
- cluster visualization dashboards
- improved ranking algorithms
- integration with LLM-based summarization

---

## Conclusion

This project demonstrates how **semantic embeddings, probabilistic clustering, and intelligent caching** can be combined to create an efficient semantic retrieval system.

The system highlights key concepts used in modern ML-powered search engines:

- semantic text representation
- probabilistic topic modeling
- vector similarity search
- intelligent query caching
- scalable API deployment

The implementation reflects practical design decisions that balance **performance, scalability, and system simplicity**.
