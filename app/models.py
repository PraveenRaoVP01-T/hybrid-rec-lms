from lightfm import LightFM
import numpy as np
import joblib


def train_model(interactions_matrix, item_features, epochs=30):
    # Hybrid: learns user/item embeddings + features
    model = LightFM(
        no_components=64, 
        loss='warp',
        learning_rate=0.05,
        item_alpha=1e-6,
        user_alpha=1e-6,
        random_state=42
        )
    model.fit(interactions_matrix, item_features=item_features, epochs=epochs)
    joblib.dump(model, 'models/hybrid_model.pkl')
    return model


# def get_recommendations(model, dataset, user_id, interactions_matrix,n=5):
#     user_mapping = dataset.mapping()[0]
#     item_mapping = dataset.mapping()[2]
#     if user_id not in user_mapping:
#         return []  # Cold start fallback: Could add pure content-based here

#     internal_user_id = user_mapping[user_id]
#     scores = model.predict(internal_user_id, np.arange(
#         interactions_matrix.shape[1]))
#     top_items = np.argsort(-scores)[:n]
#     return [list(item_mapping.keys())[list(item_mapping.values()).index(item)] for item in top_items]

def get_recommendations(model, dataset, user_id, interactions_matrix, courses,interactions,n=5):
    user_mapping, _, item_mapping, _ = dataset.mapping()

    # Cold start
    if user_id not in user_mapping:
        return get_popular_courses(interactions, courses)

    internal_user_id = int(user_mapping[user_id])

    item_count = interactions_matrix.shape[1]
    scores = model.predict(internal_user_id, np.arange(item_count))

    top_items = np.argsort(-scores)[:n]

    # Reverse mapping: internal_index → actual_course_id
    reverse_map = {v: k for k, v in item_mapping.items()}

    return [int(reverse_map[int(i)]) for i in top_items]

def get_popular_courses(interactions, courses, n=5):
    interactions['course_id'] = interactions['course_id'].astype(int)

    # Count occurrences of each course
    course_counts = interactions['course_id'].value_counts()

    print(course_counts)


    course_counts = course_counts.sort_values(ascending=False)
    # Get the top N course_ids
    top_courses = course_counts.head(n).index.tolist()

    return top_courses