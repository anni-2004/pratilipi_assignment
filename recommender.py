import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import warnings
from tqdm import tqdm
import random

warnings.filterwarnings("ignore")

class DataProcessor:
    """Handles loading and preprocessing of chapters and interactions data."""
    def __init__(self, chapters_path, interactions_path):
        self.chapters_path = chapters_path
        self.interactions_path = interactions_path
        
    def load_and_preprocess(self):
        print("Loading data...")
        chapters = pd.read_csv(self.chapters_path)
        interactions = pd.read_csv(self.interactions_path)
        
        print("Joining data...")
        df = interactions.merge(chapters, on=['chapter_id', 'book_id'], how='inner')
        
        print("Computing book stats...")
        book_stats = chapters.groupby('book_id').agg(
            total_chapters=('chapter_sequence_no', 'max')
        ).reset_index()
        
        print("Computing user-book stats...")
        # chapters_read, max_chapter_read
        ub_stats = df.groupby(['user_id', 'book_id']).agg(
            chapters_read=('chapter_id', 'count'),
            max_chapter_read=('chapter_sequence_no', 'max'),
            chapters_set=('chapter_sequence_no', lambda x: set(x))
        ).reset_index()
        
        ub_stats = ub_stats.merge(book_stats, on='book_id', how='left')
        
        print("Building Book Popularity...")
        book_pop = df.groupby('book_id').size().reset_index(name='interactions_count')
        book_pop = book_pop.sort_values('interactions_count', ascending=False)
        self.book_pop = book_pop
        
        print("Building User Genre Preferences...")
        df_tags = df[['user_id', 'tags']].dropna()
        df_tags['tags'] = df_tags['tags'].str.split('|')
        df_tags = df_tags.explode('tags')
        
        user_genres = df_tags.groupby(['user_id', 'tags']).size().reset_index(name='count')
        user_genres = user_genres.sort_values(['user_id', 'count'], ascending=[True, False])
        # get top 3 genres per user
        self.user_top_genres = user_genres.groupby('user_id').head(3).groupby('user_id')['tags'].apply(list).to_dict()
        
        # Book genres
        chapters_tags = chapters[['book_id', 'tags']].dropna().drop_duplicates('book_id')
        chapters_tags['tags'] = chapters_tags['tags'].str.split('|')
        self.book_genres = chapters_tags.set_index('book_id')['tags'].to_dict()
        
        self.book_first_chapter = chapters[chapters['chapter_sequence_no'] == 1].set_index('book_id')['chapter_id'].to_dict()
        
        return df, ub_stats, chapters

class ContinuationRecommender:
    """Heuristic engine to recommend the next chapter for in-progress books."""
    def __init__(self, book_popularity):
        self.book_pop_dict = book_popularity.set_index('book_id')['interactions_count'].to_dict()
        self.max_pop = max(self.book_pop_dict.values()) if self.book_pop_dict else 1
        
    def recommend(self, user_books, top_n=5):
        candidates = []
        for _, row in user_books.iterrows():
            book_id = row['book_id']
            chapters_read = row['chapters_read']
            max_chapter = row['max_chapter_read']
            total_chapters = row['total_chapters']
            chapters_set = row['chapters_set']
            
            if chapters_read < 1:
                continue
                
            # Find missing chapters in the sequence
            if max_chapter < total_chapters:
                next_chapter_seq = max_chapter + 1
            else:
                continue
                
            binge_score = chapters_read / total_chapters
            popularity = self.book_pop_dict.get(book_id, 0) / self.max_pop
            
            w1, w2, w3 = 1.0, 2.0, 0.1
            score = w1 * chapters_read + w2 * binge_score + w3 * popularity
            candidates.append((book_id, next_chapter_seq, score))
            
        candidates.sort(key=lambda x: x[2], reverse=True)
        return candidates[:top_n]

class DiscoveryRecommender:
    """Collaborative Filtering engine to recommend new books to users using Item-Item Similarity."""
    def __init__(self, book_genres, user_top_genres, book_first_chapter):
        self.book_genres = book_genres
        self.user_top_genres = user_top_genres
        self.book_first_chapter = book_first_chapter
        
    def fit(self, ub_stats):
        print("Building sparse matrix for Item-Item CF...")
        self.users = ub_stats['user_id'].unique()
        self.books = ub_stats['book_id'].unique()
        
        self.user_to_idx = {u: i for i, u in enumerate(self.users)}
        self.book_to_idx = {b: i for i, b in enumerate(self.books)}
        self.idx_to_book = {i: b for b, i in self.book_to_idx.items()}
        
        row = ub_stats['user_id'].map(self.user_to_idx).values
        col = ub_stats['book_id'].map(self.book_to_idx).values
        data = ub_stats['chapters_read'].astype(np.float32).values
        
        self.user_item_matrix = sp.csr_matrix((data, (row, col)), shape=(len(self.users), len(self.books)))
        
        print("Computing Item-Item similarities...")
        # Normalize columns for cosine similarity
        item_norms = np.sqrt(self.user_item_matrix.T.power(2).sum(axis=1)).A1
        item_norms[item_norms == 0] = 1e-9
        
        normalized_matrix = self.user_item_matrix.copy()
        # Scale each column
        normalized_matrix = normalized_matrix.dot(sp.diags(1.0 / item_norms))
        
        # item-item similarity sparse matrix
        self.item_sim_matrix = normalized_matrix.T.dot(normalized_matrix)
        # remove self-similarity
        self.item_sim_matrix.setdiag(0)
        self.item_sim_matrix.eliminate_zeros()
        
    def recommend(self, user_id, user_books_read, top_n=5):
        if user_id not in self.user_to_idx:
            return []
            
        user_idx = self.user_to_idx[user_id]
        user_vector = self.user_item_matrix[user_idx]
        
        # Predict scores: user_vector * item_sim_matrix
        scores = user_vector.dot(self.item_sim_matrix).toarray().flatten()
        
        # Filter already read books
        read_indices = [self.book_to_idx[b] for b in user_books_read if b in self.book_to_idx]
        scores[read_indices] = -1 # Exclude already read
        
        # Get top candidates
        num_candidates = min(20, len(scores))
        top_indices = np.argpartition(scores, -num_candidates)[-num_candidates:]
        
        user_prefs = self.user_top_genres.get(user_id, [])
        
        candidates = []
        beta = 0.5
        for idx in top_indices:
            cf_score = scores[idx]
            if cf_score <= 0:
                continue
                
            book_id = self.idx_to_book[idx]
            b_genres = self.book_genres.get(book_id, [])
            overlap = len(set(user_prefs).intersection(set(b_genres)))
            
            final_score = cf_score + beta * overlap
            candidates.append((book_id, 1, final_score)) # start at chapter sequence 1
            
        candidates.sort(key=lambda x: x[2], reverse=True)
        return candidates[:top_n]

class HybridRecommender:
    """Combines Continuation and Discovery models based on user binge scores."""
    def __init__(self, continuation_eng, discovery_eng, book_pop_dict, book_first_chapter):
        self.cont_eng = continuation_eng
        self.disc_eng = discovery_eng
        self.book_pop_dict = book_pop_dict
        self.book_first_chapter = book_first_chapter
        
    def recommend(self, user_id, user_ub_stats, top_n=5):
        # Cold start fallback
        if len(user_ub_stats) == 0:
            top_books = sorted(self.book_pop_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
            return [(b, 1, score) for b, score in top_books]
            
        avg_binge = (user_ub_stats['chapters_read'] / user_ub_stats['total_chapters']).mean()
        
        if avg_binge > 0.5:
            n_cont = int(0.7 * top_n)
            n_disc = top_n - n_cont
        else:
            n_cont = int(0.4 * top_n)
            n_disc = top_n - n_cont
            
        cont_recs = self.cont_eng.recommend(user_ub_stats, top_n=n_cont)
        
        # Request slightly more from discovery if continuation misses
        n_disc_adjusted = top_n - len(cont_recs)
        disc_recs = self.disc_eng.recommend(user_id, user_ub_stats['book_id'].tolist(), top_n=n_disc_adjusted)
            
        combined = cont_recs + disc_recs
        return combined[:top_n]

class BaselineRecommender:
    """Popularity-based recommender for baseline comparison."""
    def __init__(self, book_popularity):
        self.book_pop_dict = book_popularity.set_index('book_id')['interactions_count'].to_dict()
        
    def recommend(self, user_id, train_rows, top_n=5):
        read_books = set(train_rows['book_id'].tolist()) if len(train_rows) > 0 else set()
        candidates = []
        for b, count in sorted(self.book_pop_dict.items(), key=lambda x: x[1], reverse=True):
            if b not in read_books:
                candidates.append((b, 1, count))
            if len(candidates) >= top_n:
                break
        return candidates

def evaluate_offline(ub_stats, recommender, baseline_recommender):
    random.seed(42)
    users = ub_stats['user_id'].unique()
    test_users = random.sample(list(users), min(2000, len(users)))
    
    hits_discovery = 0
    hits_discovery_base = 0
    total_discovery = 0
    
    hits_continuation = 0
    total_continuation = 0
    
    ub_stats_test = ub_stats[ub_stats['user_id'].isin(test_users)]
    
    for user_id in tqdm(test_users, desc="Offline Eval"):
        user_rows = ub_stats_test[ub_stats_test['user_id'] == user_id].copy()
        if len(user_rows) < 2:
            continue
            
        # 1. Discovery Evaluation
        hidden_idx = random.choice(user_rows.index)
        hidden_book = user_rows.loc[hidden_idx, 'book_id']
        train_rows = user_rows.drop(hidden_idx)
        
        recs = recommender.recommend(user_id, train_rows, top_n=10)
        rec_books = [b for b, seq, score in recs]
        if hidden_book in rec_books:
            hits_discovery += 1
            
        base_recs = baseline_recommender.recommend(user_id, train_rows, top_n=10)
        base_rec_books = [b for b, s, c in base_recs]
        if hidden_book in base_rec_books:
            hits_discovery_base += 1
            
        total_discovery += 1
        
        # 2. Continuation Evaluation
        # 2. Continuation Evaluation (only for meaningful progression cases)
        cont_cands = train_rows[train_rows['max_chapter_read'] >= 2]

        if len(cont_cands) > 0:
            cont_idx = random.choice(cont_cands.index)
            book_cont = train_rows.loc[cont_idx, 'book_id']
            max_c = train_rows.loc[cont_idx, 'max_chapter_read']
            
            temp_rows = train_rows.copy()
            temp_rows.loc[cont_idx, 'max_chapter_read'] = max_c - 1
            temp_rows.loc[cont_idx, 'chapters_read'] -= 1
            
            s = set(temp_rows.loc[cont_idx, 'chapters_set'])
            if max_c in s:
                s.remove(max_c)
            temp_rows.at[cont_idx, 'chapters_set'] = s
            
            recs_c = recommender.cont_eng.recommend(temp_rows, top_n=20)
            rec_seqs = [(b, seq) for b, seq, _ in recs_c]
            
            # STRICT correct evaluation
            if (book_cont, max_c) in rec_seqs:
                hits_continuation += 1
                
            total_continuation += 1
            
    print(f"\n--- Evaluation Results (Top-10) ---")
    print(f"Discovery Hit Rate (Hybrid): {hits_discovery / total_discovery:.4f}")
    print(f"Discovery Hit Rate (Baseline): {hits_discovery_base / total_discovery:.4f}")
    if total_continuation > 0:
        print(f"Continuation Recall (Hybrid): {hits_continuation / total_continuation:.4f}")

def main():
    processor = DataProcessor(r"c:\Users\gosku\pratilipi\data\chapters.csv", r"c:\Users\gosku\pratilipi\data\interactions.csv")
    df, ub_stats, chapters = processor.load_and_preprocess()
    
    print("\nInitializing Recommenders...")
    cont_eng = ContinuationRecommender(processor.book_pop)
    disc_eng = DiscoveryRecommender(processor.book_genres, processor.user_top_genres, processor.book_first_chapter)
    
    disc_eng.fit(ub_stats)
    
    hybrid_eng = HybridRecommender(cont_eng, disc_eng, processor.book_pop.set_index('book_id')['interactions_count'].to_dict(), processor.book_first_chapter)
    baseline_eng = BaselineRecommender(processor.book_pop)
    
    evaluate_offline(ub_stats, hybrid_eng, baseline_eng)
    
    print("\n--- Sample Recommendations ---")
    users = ub_stats['user_id'].unique()
    
    user_counts = ub_stats.groupby('user_id').size()
    heavy_users = user_counts[user_counts > 10].index.tolist()
    if heavy_users:
        u_heavy = random.choice(heavy_users)
        recs = hybrid_eng.recommend(u_heavy, ub_stats[ub_stats['user_id'] == u_heavy], top_n=5)
        print(f"\nHeavy User ({u_heavy}) Top 5 Recommendations (book_id, chapter_seq, score):")
        for r in recs: print(f"  {r}")
        
    light_users = user_counts[user_counts <= 2].index.tolist()
    if light_users:
        u_light = random.choice(light_users)
        recs = hybrid_eng.recommend(u_light, ub_stats[ub_stats['user_id'] == u_light], top_n=5)
        print(f"\nLight User ({u_light}) Top 5 Recommendations (book_id, chapter_seq, score):")
        for r in recs: print(f"  {r}")
        
    print("\nCold Start User Top 5 Recommendations (book_id, chapter_seq, score):")
    cold_recs = hybrid_eng.recommend('new_user_123', pd.DataFrame(), top_n=5)
    for r in cold_recs: print(f"  {r}")

if __name__ == "__main__":
    main()
