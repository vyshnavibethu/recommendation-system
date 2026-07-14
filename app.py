# Import required libraries
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Sample movie dataset
data = {
    'title': [
        'The Matrix', 'John Wick', 'Avengers', 'Titanic', 'The Notebook',
        'Inception', 'Interstellar', 'The Godfather', 'The Dark Knight', 'Toy Story'
    ],
    'description': [
        'sci-fi action hacker future',
        'action assassin revenge dog',
        'superheroes marvel action battle',
        'romantic tragedy ship iceberg',
        'romantic drama notebook love',
        'dream mind thriller sci-fi',
        'space time sci-fi future',
        'mafia crime drama family',
        'batman joker dark action',
        'animation toys adventure friendship'
    ]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# 2. Convert text descriptions to numeric features using TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['description'])

# 3. Compute cosine similarity between movies
similarity_matrix = cosine_similarity(tfidf_matrix)

# 4. Function to recommend movies based on input title
def recommend_movies(title, top_n=5):
    # Check if movie is in the dataset
    if title not in df['title'].values:
        return "❌ Movie not found in the database!"
    
    # Get the index of the movie
    idx = df[df['title'] == title].index[0]
    
    # Get similarity scores for the movie
    sim_scores = list(enumerate(similarity_matrix[idx]))
    
    # Sort by similarity score (descending) and exclude itself
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    
    # Get the recommended movie titles
    recommended_titles = [df.iloc[i[0]]['title'] for i in sim_scores]
    
    return recommended_titles

# 5. Try out a recommendation
movie_name = 'Inception'
print(f"\n🎬 Recommended movies similar to '{movie_name}':")
recommendations = recommend_movies(movie_name)
for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec}")
