# RAG Retrieval Strategies

This document explains the 4 retrieval strategies implemented in this project.

## Overview

The system uses a **hybrid retrieval approach** that combines:
1. Semantic search (embedding-based)
2. Keyword search (BM25)
3. Maximum Marginal Relevance (MMR)
4. Metadata filtering

## Strategy 1: Similarity Score Threshold

**What it does:** Only returns documents above a certain relevance threshold.

**Implementation:**
```python
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "score_threshold": 0.7,  # Only return if >70% similar
        "k": 5
    }
)
```

**When to use:**
- When you want to avoid irrelevant results
- When precision is more important than recall

**Example:**
- Query: "What is malloc?"
- Without threshold: Returns 3 results even if 2 are about memory but not malloc
- With threshold: Only returns chunks specifically about malloc

## Strategy 2: MMR (Maximum Marginal Relevance)

**What it does:** Returns diverse results that cover different aspects of the topic.

**Implementation:**
```python
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,              # Return 5 results
        "fetch_k": 20,       # Consider 20 candidates
        "lambda_mult": 0.7   # 70% relevance, 30% diversity
    }
)
```

**When to use:**
- When you want comprehensive coverage of a topic
- To avoid redundant information from similar chunks

**Example:**
- Query: "How does memory allocation work?"
- Without MMR: Might return 5 chunks all from the same section about malloc
- With MMR: Returns chunks about malloc, free(), heap, stack, and memory layout

## Strategy 3: Hybrid Search (BM25 + Semantic)

**What it does:** Combines keyword matching (BM25) with semantic understanding (embeddings).

**Implementation:**
```python
# Semantic retriever
semantic_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.7}
)

# Keyword retriever
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 3

# Combine (70% semantic, 30% keyword)
hybrid_retriever = EnsembleRetriever(
    retrievers=[semantic_retriever, bm25_retriever],
    weights=[0.7, 0.3]
)
```

**When to use:**
- For technical documentation with specific terminology
- When exact term matching is important

**Example:**
- Query: "pthread_create function"
- Semantic only: Might miss if exact function name isn't in similar context
- Hybrid: BM25 finds "pthread_create" keyword, semantic finds related concepts

## Strategy 4: Metadata Filtering

**What it does:** Filters results by document properties (lecture number, document type, topic).

**Metadata structure:**
```python
{
    "filename": "05-pointers.pdf",
    "doc_type": "lecture",           # "lecture" or "supplemental"
    "topic": "pointers",
    "lecture_number": "05"            # Only for numbered lectures
}
```

**Implementation:**
```python
# Filter by lecture
retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 5,
        "filter": {"lecture_number": "05"}
    }
)

# Filter by document type
retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 5,
        "filter": {"doc_type": "supplemental"}
    }
)
```

**When to use:**
- When user asks "What is lecture 5 about?"
- When searching only in supplemental materials (e.g., git tutorial)
- To scope search to specific topics

**Example:**
- Query: "What is lecture 05 about?"
- Without filter: Searches all documents
- With filter: Only searches lecture 05 content

## Current Default Configuration

The system uses a **hybrid approach by default**:

```python
def _create_hybrid_retriever(self):
    # MMR for diversity
    semantic_retriever = self.vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.7}
    )

    # BM25 for keyword matching
    bm25_retriever = BM25Retriever.from_documents(self.chunks)
    bm25_retriever.k = 3

    # Combine: 70% semantic, 30% keyword
    return EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[0.7, 0.3]
    )
```

## Comparison Table

| Strategy | Pros | Cons | Best For |
|----------|------|------|----------|
| **Similarity Threshold** | Prevents irrelevant results | May return nothing if threshold too high | High precision queries |
| **MMR** | Diverse results, no redundancy | Slightly slower | Broad topic exploration |
| **Hybrid (BM25 + Semantic)** | Catches exact terms + concepts | More complex setup | Technical docs |
| **Metadata Filtering** | Precise scoping | Requires good metadata | Structured content |

## How to Switch Strategies

To use a different retriever, modify `react_agent.py` line 75:

```python
# Option 1: Hybrid (current default)
retriever = self._create_hybrid_retriever()

# Option 2: Similarity threshold
retriever = self._create_similarity_threshold_retriever()

# Option 3: Metadata filtered (e.g., only lecture 05)
retriever = self._create_filtered_retriever(lecture_number="05")

# Option 4: Multiple filters
retriever = self._create_filtered_retriever(doc_type="supplemental")
```

## Performance Characteristics

- **Semantic search**: Fast (~50ms), good for conceptual queries
- **MMR**: Medium (~100ms), considers more candidates
- **BM25**: Very fast (~10ms), exact matching
- **Hybrid**: Medium (~100ms), best overall quality
- **Metadata filtering**: Fast (~30ms), reduces search space

## Why This Matters

**Before (fixed k=3):**
- Query: "Tell me about malloc"
- Returns: 3 chunks even if 2 are irrelevant
- Problem: Pollutes context with noise

**After (hybrid with MMR):**
- Query: "Tell me about malloc"
- Returns: 3-5 relevant chunks from different sections
- Includes: malloc definition, usage examples, common mistakes
- Problem solved: Better context, more comprehensive answers
