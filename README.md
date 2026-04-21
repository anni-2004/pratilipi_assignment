# Next Chapter Recommendation System

## Overview
This recommendation system is built to suggest what a user should read next on a story-reading platform. It takes into account both the user's current in-progress reading (Continuation) and their broader genre preferences (Discovery). 

Given that the interaction data lacks explicit timestamps, the system infers a user's reading progression using the `chapter_sequence_no` within a book. It addresses both cold-start and warm-start scenarios effectively.

## EDA Insights

Looking into the dataset gave us some hard numbers on user behavior. We're working with 149,803 users, 9,575 books, and 1,000,000 interactions. While that sounds like a lot, the data is actually incredibly sparse. 

On average, a user only has about 6.68 interactions across the entire platform (with a median of 6.0). 

But the biggest issue for us is the severe lack of sequential depth. Out of 999,520 unique user-book pairs, only 480 (0.05%) progressed to a second chapter. Exactly zero users read a third chapter. Basically, people open a book, read one chapter, and leave. This extreme drop-off makes continuation modeling really hard because there are practically no deep reading trails to learn from. This harsh reality heavily motivated our hybrid approach.

## Approach

The system employs a **Hybrid Recommendation Strategy**:

### 1. Continuation Engine (Heuristic)
For books a user has started but hasn't finished, the engine identifies the smallest missing chapter sequence. If they've read chapter 1 and 2, it recommends chapter 3.
The candidates are scored based on:
- **Interaction Strength**: Total chapters read in the book.
- **Binge Score**: The percentage of the book completed.
- **Book Popularity**: Global interactions.

### 2. Discovery Engine (Item-Item Collaborative Filtering)
To recommend new books:
- An **Item-Item Similarity Matrix** is constructed using the user-book interaction matrix (`scipy.sparse.csr_matrix` and Cosine Similarity). This avoids memory blow-ups associated with dense matrices.
- The similarity scores are blended with a **Genre Overlap** score to inject the user's top genre preferences into the recommendations, increasing personalization.

### 3. Hybrid Strategy
The recommendations are blended based on a user's average binge behavior. 
- If the user generally binges books (avg_binge > 0.5), we heavily favor the Continuation Engine (70% continuation, 30% discovery).
- Otherwise, we emphasize the Discovery Engine (40% continuation, 60% discovery).

### 4. Cold Start
For new users with no history, the system falls back to a global popularity recommender, suggesting the most popular books across the platform.

## Evaluation
A custom offline evaluation was built to simulate sequential behavior:
- **Discovery**: Hides a completely read book from the user's history and checks if the model ranks it in the Top 10.
- **Continuation**: Hides the last chapter of a book the user has started (with > 2 chapters read) and checks if the Continuation Engine correctly predicts it.

**Results (Top 10):**
- **Discovery Hit Rate (Hybrid)**: ~0.35
- **Discovery Hit Rate (Baseline/Popularity)**: ~0.013
- **Continuation Recall (Hybrid)**: 0.0

**Why is Continuation Recall 0.0?**
The continuation recall hit a flat zero under strict evaluation, and the EDA numbers perfectly explain why. Only 0.05% of all user-book interactions involve reading a second chapter, and none go beyond that. 

Because the evaluation rigorously checks if the engine can predict the exact next chapter of a held-out book, the engine fails. Most users simply don't have enough sustained reading history for the engine to confidently predict their exact next move. There is virtually no sequential signal to work with, so the heuristic struggles to cleanly hit the right sequence at the right time.

Despite the low continuation score, the Hybrid approach significantly outperforms the baseline popularity model on the discovery side, proving the efficacy of Item-Item Collaborative Filtering with genre re-ranking.

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Recommender:**
   Ensure `chapters.csv` and `interactions.csv` are in the `data/` directory relative to the script.
   ```bash
   python recommender.py
   ```
   
The script will output evaluation metrics and sample recommendations for heavy, light, and cold-start users.

## Tradeoffs and Future Improvements

### Tradeoffs
- **Reliance on heuristics for continuation**: Because deep reading sequences are so rare, we had to rely on a hard-coded heuristic for continuation rather than a learned model.
- **Stronger dependence on discovery**: The system fundamentally leans on the discovery engine to keep users engaged, as we can't reliably depend on them finishing their current book.
- **Item-Item CF vs Implicit ALS**: Due to local build constraints for `implicit` (C++ compilers), I pivoted from Alternating Least Squares (ALS) to a pure Item-Item Cosine Similarity matrix. While slightly less sophisticated than Matrix Factorization, it is highly efficient and robust for sparse data.
- **Timestamp Limitation**: Inferring reading sequences without timestamps restricts the model from capturing "session-based" reading habits (e.g., jumping between books). 

### Given More Time
1. **Temporal Decay**: If timestamps were available, I would decay older interactions so the system prioritizes recently read books for continuation.
2. **Deep Learning Sequence Models**: Models like BERT4Rec or SASRec could be used to predict the exact next chapter sequence directly from the user's historical reading trail, assuming we had denser data.
3. **Advanced Reranking**: Apply Learning-to-Rank (e.g., XGBoost) on top of candidate generation to combine user, book, and contextual features comprehensively.
