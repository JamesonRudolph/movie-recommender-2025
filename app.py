import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import sqlite3
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity
from surprise import Reader, Dataset, SVD
from surprise.model_selection import cross_validate, train_test_split

# --- CONSTANTS ---
POSTER_DIR = os.path.join(os.path.dirname(__file__), 'poster_downloads')
DB_PATH = 'user_preferences.db'

# --- SETUP SQLITE ---
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
c = conn.cursor()
c.execute('''
CREATE TABLE IF NOT EXISTS preferences (
    user_id TEXT,
    movie_title TEXT,
    poster_path TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
''')
conn.commit()

# --- DATA LOADING & PROCESSING ---

@st.cache_data(show_spinner=False)
def load_data():
    df1 = pd.read_csv('imdb_data/tmdb_5000_credits.csv')
    df2 = pd.read_csv('imdb_data/tmdb_5000_movies.csv')
    df1.columns = ['id', 'title', 'cast', 'crew']
    df2 = df2.merge(df1, on='id')
    return df2

df2 = load_data()

# --- ASSIGN LOCAL POSTERS ---

def get_local_poster_by_id(movie_id):
    if not os.path.exists(POSTER_DIR):
        return None
    for fname in os.listdir(POSTER_DIR):
        if fname.endswith('.jpg'):
            parts = fname.split('_')
            if len(parts) == 2:
                _, id_part = parts
                id_part = id_part.replace('.jpg', '')
                if id_part == str(movie_id):
                    return os.path.join(POSTER_DIR, fname)
    return None

@st.cache_data(show_spinner=False)
def assign_local_posters(df):
    poster_paths = []
    for movie_id in df['id']:
        poster_path = get_local_poster_by_id(movie_id)
        poster_paths.append(poster_path)
    df = df.copy()
    df['poster_local'] = poster_paths
    return df

df2 = assign_local_posters(df2)

# --- PREPARE DATA FOR RECOMMENDATIONS ---

# Weighted rating for popularity based recommendation
C = df2['vote_average'].mean()
m = df2['vote_count'].quantile(0.9)
q_movies = df2.copy().loc[df2['vote_count'] >= m]

def weighted_rating(x, m=m, C=C):
    v = x['vote_count']
    R = x['vote_average']
    return (v/(v+m) * R) + (m/(m+v) * C)

q_movies['score'] = q_movies.apply(weighted_rating, axis=1)
q_movies = q_movies.sort_values('score', ascending=False)

# --- CONTENT-BASED FILTERING (OVERVIEW) ---

tfidf = TfidfVectorizer(stop_words='english')
df2['overview'] = df2['overview'].fillna('')
tfidf_matrix = tfidf.fit_transform(df2['overview'])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
indices = pd.Series(df2.index, index=df2['title']).drop_duplicates()

def get_recommendations_content(title, cosine_sim=cosine_sim):
    idx = indices.get(title, None)
    if idx is None:
        return []
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return df2.iloc[movie_indices]

# --- METADATA-BASED FILTERING (cast, crew, keywords, genres) ---

from ast import literal_eval

features = ['cast', 'crew', 'keywords', 'genres']
for feature in features:
    df2[feature] = df2[feature].apply(literal_eval)

def get_director(x):
    for i in x:
        if i['job'] == 'Director':
            return i['name']
    return np.nan

def get_list(x):
    if isinstance(x, list):
        names = [i['name'] for i in x]
        if len(names) > 3:
            names = names[:3]
        return names
    return []

df2['director'] = df2['crew'].apply(get_director)
for feature in ['cast', 'keywords', 'genres']:
    df2[feature] = df2[feature].apply(get_list)

def clean_data(x):
    if isinstance(x, list):
        return [str.lower(i.replace(" ", "")) for i in x]
    elif isinstance(x, str):
        return str.lower(x.replace(" ", ""))
    else:
        return ''

for feature in ['cast', 'keywords', 'director', 'genres']:
    df2[feature] = df2[feature].apply(clean_data)

def create_soup(x):
    return ' '.join(x['keywords']) + ' ' + ' '.join(x['cast']) + ' ' + x['director'] + ' ' + ' '.join(x['genres'])

df2['soup'] = df2.apply(create_soup, axis=1)

count = CountVectorizer(stop_words='english')
count_matrix = count.fit_transform(df2['soup'])
cosine_sim2 = cosine_similarity(count_matrix, count_matrix)
df2 = df2.reset_index()
indices2 = pd.Series(df2.index, index=df2['title'])

def get_recommendations_metadata(title, cosine_sim=cosine_sim2):
    idx = indices2.get(title, None)
    if idx is None:
        return []
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return df2.iloc[movie_indices]

# --- COLLABORATIVE FILTERING WITH SURPRISE ---

ratings = pd.read_csv('movie_data/ratings_small.csv')

reader = Reader()
data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
trainset = data.build_full_trainset()
svd = SVD()
svd.fit(trainset)

def get_recommendations_collaborative(user_id, top_n=10):
    # Predict scores for all movies for this user
    user_movies = ratings[ratings['userId'] == user_id]['movieId'].tolist()
    all_movie_ids = df2['id'].tolist()
    preds = []
    for movie_id in all_movie_ids:
        if movie_id not in user_movies:
            pred = svd.predict(user_id, movie_id)
            preds.append((movie_id, pred.est))
    preds.sort(key=lambda x: x[1], reverse=True)
    top_movie_ids = [p[0] for p in preds[:top_n]]
    recs = df2[df2['id'].isin(top_movie_ids)]
    return recs

# --- UTILS: DISPLAY POSTER ---

def display_movie_with_poster(title):
    movie_row = df2[df2['title'] == title]
    if movie_row.empty:
        st.write(title)
        return
    poster_path = movie_row.iloc[0]['poster_local']
    if poster_path and os.path.exists(poster_path):
        st.image(poster_path, caption=title, use_column_width=True)
    else:
        st.write(title)

# --- SAVE AND LOAD USER PREFERENCES ---

def save_user_preferences(user_id, movie_titles):
    for title in movie_titles:
        movie_row = df2[df2['title'] == title]
        if movie_row.empty:
            continue
        poster_path = movie_row.iloc[0]['poster_local']
        c.execute(
            "INSERT INTO preferences (user_id, movie_title, poster_path) VALUES (?, ?, ?)",
            (user_id, title, poster_path)
        )
    conn.commit()

def load_user_preferences(user_id):
    c.execute("SELECT movie_title, poster_path, timestamp FROM preferences WHERE user_id = ? ORDER BY timestamp DESC", (user_id,))
    return c.fetchall()

# --- STREAMLIT APP UI ---

st.title("🎬 Movie Preference Predictor")

# User Login
user_id = st.text_input("Enter your User ID", value="user1")

# Select multiple favorite movies
movie_list = df2['title'].tolist()
selected_movies = st.multiselect("Select your favorite movies", movie_list)

# Choose recommendation algorithm
algo = st.selectbox("Choose recommendation algorithm", 
                    options=['Popularity Weighted', 'Content-Based (Overview)', 'Metadata-Based (Cast/Genres)', 'Collaborative Filtering (User Rating)'])

# Filter genres
all_genres = sorted(set(g for sublist in df2['genres'] for g in sublist))
selected_genres = st.multiselect("Filter movies by genre(s)", all_genres)

# Filter movie list by genre
if selected_genres:
    mask = df2['genres'].apply(lambda gs: any(g in gs for g in selected_genres))
    filtered_movies = df2[mask]
    filtered_movie_list = filtered_movies['title'].tolist()
else:
    filtered_movie_list = movie_list

# Show filtered movies if needed
if selected_movies:
    for sm in selected_movies:
        if sm not in filtered_movie_list:
            st.warning(f"Warning: Selected movie '{sm}' does not match genre filter.")

# Button to get recommendations
if st.button("Get Recommendations"):

    if not selected_movies:
        st.error("Please select at least one favorite movie.")
    else:
        # Save preferences
        save_user_preferences(user_id, selected_movies)
        st.success("Preferences saved!")

        # Gather recommendations
        recommendations = pd.DataFrame()

        if algo == 'Popularity Weighted':
            recommendations = q_movies[q_movies['title'].isin(selected_movies) == False].head(20)

        elif algo == 'Content-Based (Overview)':
            recs = pd.DataFrame()
            for movie in selected_movies:
                rec = get_recommendations_content(movie)
                recs = pd.concat([recs, rec])
            recommendations = recs.drop_duplicates().head(20)

        elif algo == 'Metadata-Based (Cast/Genres)':
            recs = pd.DataFrame()
            for movie in selected_movies:
                rec = get_recommendations_metadata(movie)
                recs = pd.concat([recs, rec])
            recommendations = recs.drop_duplicates().head(20)

        elif algo == 'Collaborative Filtering (User Rating)':
            try:
                user_id_int = int(user_id)
                recommendations = get_recommendations_collaborative(user_id_int)
            except ValueError:
                st.error("For Collaborative Filtering, User ID must be an integer.")
                recommendations = pd.DataFrame()

        # Apply genre filter to recommendations if selected
        if selected_genres and not recommendations.empty:
            mask = recommendations['genres'].apply(lambda gs: any(g in gs for g in selected_genres))
            recommendations = recommendations[mask]

        if recommendations.empty:
            st.warning("No recommendations found for your selection.")
        else:
            st.subheader("Recommendations:")
            for idx, row in recommendations.iterrows():
                poster_path = row['poster_local']
                if poster_path and os.path.exists(poster_path):
                    st.image(poster_path, caption=row['title'], use_column_width=True)
                else:
                    st.write(row['title'])

# Show saved preferences
st.sidebar.header("Your Saved Preferences")
prefs = load_user_preferences(user_id)
if prefs:
    for title, poster_path, timestamp in prefs:
        if poster_path and os.path.exists(poster_path):
            st.sidebar.image(poster_path, caption=f"{title}\nSaved on: {timestamp}", use_column_width=True)
        else:
            st.sidebar.write(f"{title} (Saved on: {timestamp})")
else:
    st.sidebar.write("No saved preferences found.")

st.sidebar.markdown("---")
