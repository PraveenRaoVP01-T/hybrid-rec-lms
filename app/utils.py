import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
from lightfm.data import Dataset


def load_data():
    interactions = pd.read_csv('data/interactions.csv')
    courses = pd.read_csv('data/courses.csv')
    return interactions, courses


def preprocess(interactions, courses):
    # Create user-item matrix (sparse)
    
    # print("Interactions:- ")
    # print(interactions)
    # print("Courses:- ")
    # print(courses)
    
    dataset = Dataset()
    dataset.fit(users=interactions['user_id'].unique(
    ), items=interactions['course_id'].unique())

    (interactions_matrix, weights) = dataset.build_interactions(
        [(row['user_id'], row['course_id'], row['interaction_type'])
         for _, row in interactions.iterrows()]
    )

    # Content features: TF-IDF on descriptions + tags
    courses['features'] = courses['description'] + ' ' + courses['tags']
    vectorizer = TfidfVectorizer(max_features=100)  # Limit for POC
    item_features = vectorizer.fit_transform(courses['tags'])
    item_features = csr_matrix(item_features)  # Sparse for efficiency

    return dataset, interactions_matrix, item_features
