import pickle
import os
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity 
from matplotlib import pyplot as plt

def load_words_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    with open(model_path, 'rb') as file:
        model = pickle.load(file)

    return model

def save_words_model(model, model_path):
    with open(model_path, 'wb') as file:
        pickle.dump(model, file)

def reduce_dimensions_with_pca(df, n_components=3):
    # Створюємо екземпляр PCA з 3 компонентами
    pca = PCA(n_components=n_components)
    
    # Виконуємо PCA-трансформацію
    reduced_vectors = pca.fit_transform(df)
    
    # Створюємо новий DataFrame з 3-вимірними векторами
    reduced_df = pd.DataFrame(reduced_vectors, index=df.index, columns=['x', 'y', 'z'])

    return reduced_df

def find_nearest_word_by_word(word, df):
    if word not in df.index:
        raise ValueError(f"Word not found in the model: {word}")

    word_vector = df.loc[word].values.reshape(1, -1)
    similarities = cosine_similarity(word_vector, df.values)
    nearest_index = similarities.argsort()[0][-2]  # Get the second nearest (first is the word itself)
    nearest_word = df.index[nearest_index]

    return nearest_word

def find_nearest_word_by_vector(vector, df):
    similarities = cosine_similarity(vector.reshape(1, -1), df.values)
    nearest_index = similarities.argsort()[0][-2]  # Get the second nearest
    nearest_vector = df.values[nearest_index]   
    nearest_word = df.index[nearest_index]

    return nearest_word, nearest_vector

def visualize_word_embeddings(df):
    plt.figure(figsize=(12, 8))
    plt.scatter(df['x'], df['y'], alpha=0.7)

    for i, word in enumerate(df.index):
        plt.annotate(word, (df['x'][i], df['y'][i]), fontsize=9)

    plt.title("2D Visualization of Word Embeddings")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.grid()
    plt.show()

def visualize_word_embeddings_3d(df, draw_vectors=False):
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(df['x'], df['y'], df['z'], alpha=0.7)

    for i, word in enumerate(df.index):
        ax.text(df['x'][i], df['y'][i], df['z'][i], word, fontsize=9)

    if draw_vectors:
        # Візуалізація векторів, що формують площину
        vec1 = df.iloc[0].values
        vec2 = df.iloc[1].values
        vec3 = df.iloc[2].values
        ax.quiver(0, 0, 0, vec1[0], vec1[1], vec1[2], color='red', arrow_length_ratio=0.1, label=df.index[0])
        ax.quiver(0, 0, 0, vec2[0], vec2[1], vec2[2], color='blue', arrow_length_ratio=0.1, label=df.index[1])
        ax.quiver(0, 0, 0, vec3[0], vec3[1], vec3[2], color='green', arrow_length_ratio=0.1, label=df.index[2])

    ax.set_title("3D Visualization of Word Embeddings")
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.set_zlabel("PCA Component 3")
    plt.show()

def get_vectors_angle(vector1, vector2):
    # Обчислюємо косинус кута між двома векторами
    cos_angle = cosine_similarity(vector1.reshape(1, -1), vector2.reshape(1, -1))[0][0]
    angle = np.arccos(cos_angle)  # Кут в радіанах
    return np.degrees(angle)  # Перетворюємо в градуси

if __name__ == "__main__":

    model_path = 'word_embeddings_subset.p'
    words_model = pd.DataFrame(load_words_model(model_path)).T
    words_pca = reduce_dimensions_with_pca(words_model)

    print(words_pca.head())
    print(type(words_pca))

    visualize_word_embeddings(words_pca)
    visualize_word_embeddings_3d(words_pca)

    print(find_nearest_word_by_word("China", words_pca))
    print(find_nearest_word_by_word("Nuuk", words_pca))
    print(find_nearest_word_by_word("country", words_pca))

    # Знайдемо векторний добуток для нового вектора 1
    beijing_vector = words_pca.loc["Beijing"].values.reshape(1, -1)
    china_vector = words_pca.loc["China"].values.reshape(1, -1)
    new_vector1 = np.cross(beijing_vector, china_vector)
    print("Новий вектор 1:", new_vector1)

    # Знайдемо найближчі слова для нового вектора
    print(find_nearest_word_by_vector(new_vector1, words_pca))

    # Знайдемо векторний добуток для нового вектора 2
    France_vector = words_pca.loc["France"].values.reshape(1, -1)
    Ukraine_vector = words_pca.loc["Ukraine"].values.reshape(1, -1)
    new_vector2 = np.cross(France_vector, Ukraine_vector)
    print("Новий вектор 2:", new_vector2)
    nearest_new_word2, nearest_new_vector2 = find_nearest_word_by_vector(new_vector2, words_pca)
    print("Найближче слово для нового вектора 2:", nearest_new_word2)
    df_new2 = pd.DataFrame([France_vector.flatten(), Ukraine_vector.flatten(), new_vector2.flatten(), nearest_new_vector2.flatten()], columns=["x", "y", "z"], index=["France", "Ukraine", "New Vector 2", nearest_new_word2])
    print(df_new2)
    visualize_word_embeddings(df_new2)
    visualize_word_embeddings_3d(df_new2, draw_vectors=True)

    France_Ukraine_angle = get_vectors_angle(France_vector, Ukraine_vector)
    print(f"Кут між векторами Франції та України: {France_Ukraine_angle:0.2f} градусів")

    beijing_china_angle = get_vectors_angle(beijing_vector, china_vector)
    print(f"Кут між векторами Пекіна та Китаю: {beijing_china_angle:0.2f} градусів")
