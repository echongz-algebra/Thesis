#!/usr/bin/env python
# coding: utf-8

# In[10]:


ratings100k = pd.read_csv('./ml-latest-small/ratings.csv')
movies100k = pd.read_csv('./ml-latest-small/movies.csv')

ratings32 = pd.read_csv('./potential dataset/ml-32m/ml-32m/ratings.csv')
movies32 = pd.read_csv('./potential dataset/ml-32m/ml-32m/movies.csv')


# In[1]:


#Test visualisation of results


import pandas as pd
import matplotlib.pyplot as plt

data = [
    ("Most-Watched", "Non-personalised", 0.0215),
    ("Top-Rated", "Non-personalised", 0.0031),
    ("Weighted Top-Rated", "Non-personalised", 0.0318),
    ("Random", "Non-personalised", 0.0013),
    ("Content-Based", "Content-based", 0.0057),
    ("User-Based CF", "Memory-based CF", 0.0095),
    ("Item-Based CF", "Memory-based CF", 0.0004),
    ("SVD", "Matrix Factorisation", 0.0375),
    ("EASE", "Linear CF", 0.0483),
    ("BPR", "Pairwise CF", 0.0461),
    ("AutoRec", "Deep Learning CF", 0.0013),
    ("NCF", "Deep Learning CF", 0.0239),
    ("LightGCN", "Graph-based CF", 0.0451),
    ("NGCF", "Graph-based CF", 0.0250),
    ("SimpleGraphCF", "Graph-based CF", 0.0473),
    ("Hybrid", "Hybrid", 0.0354),
]

df = pd.DataFrame(data, columns=["Model", "Category", "NDCG"])


# In[4]:


df_sorted = df.sort_values("NDCG", ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(df_sorted["Model"], df_sorted["NDCG"], edgecolor="black")
plt.xlabel("NDCG@10")
plt.ylabel("Model")
plt.title("Model Comparison by NDCG@10 for ML100k_temporal")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


# In[3]:


category_ndcg = df.groupby("Category")["NDCG"].mean().sort_values(ascending=False)

plt.figure(figsize=(8, 5))
plt.bar(category_ndcg.index, category_ndcg.values, edgecolor="black")
plt.xticks(rotation=30, ha="right")
plt.ylabel("Average NDCG@10")
plt.title("Average NDCG@10 by Model Category")
plt.tight_layout()
plt.show()


# In[21]:


ratings100k.head()


# In[7]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

n_users = ratings100k['userId'].nunique()
n_movies = ratings100k['movieId'].nunique()
n_ratings = len(ratings100k)

n_users2 = ratings32['userId'].nunique()
n_movies2 = ratings32['movieId'].nunique()
n_ratings2 = len(ratings32)

print(f"Number of users: {n_users}")
print(f"Number of movies: {n_movies}")
print(f"Number of ratings: {n_ratings}")

print(f"Number of users: {n_users2}")
print(f"Number of movies: {n_movies2}")
print(f"Number of ratings: {n_ratings2}")


# In[11]:


# Split genres
movies100k['genres_list'] = movies100k['genres'].str.split('|')

# Explode into one genre per row
genre_df = movies100k.explode('genres_list')

# Count genres
genre_counts = genre_df['genres_list'].value_counts()

print(f"Number of unique genres: {genre_counts.shape[0]}")
print(genre_counts)


movies32['genres_list'] = movies32['genres'].str.split('|')

# Explode into one genre per row
genre2_df = movies32.explode('genres_list')

# Count genres
genre2_counts = genre2_df['genres_list'].value_counts()

print(f"Number of unique genres: {genre2_counts.shape[0]}")
print(genre2_counts)


# In[53]:


plt.figure(figsize=(8, 5))
genre_counts.sort_values(ascending=False).plot(kind='bar', color='royalblue', edgecolor='black', linewidth=1.0)
plt.xlabel("Genre")
plt.ylabel("Number of Movies")
plt.title("Distribution of Movie Genres for MovieLens100k")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Add labels on the bars
for i, count in enumerate(genre_counts):
    plt.text(i, count + 0.5, str(count), ha='center', va='bottom', fontsize=10)

plt.grid(False) 
plt.show()


# In[55]:


plt.figure(figsize=(8, 5))
genre2_counts.sort_values(ascending=False).plot(kind='bar', color='darkslategrey',  edgecolor='black', linewidth=1.0)
plt.xlabel("Genre")
plt.ylabel("Number of Movies")
plt.title("Distribution of Movie Genres for MovieLens32M")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Add labels on the bars
for i, count in enumerate(genre2_counts):
    plt.text(i, count + 0.5, str(count), ha='center', va='bottom', fontsize=10)

plt.grid(False) 
plt.show()


# In[45]:



plt.figure(figsize=(8, 5))
plt.hist(
    ratings100k['rating'],
    bins=9,
    color='royalblue',
    edgecolor='black',   # border color
    linewidth=1.0        # border thickness
)
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.title("Rating Distribution for MovieLens100k")
plt.tight_layout()
plt.grid(False)
plt.show()


# In[44]:




plt.figure(figsize=(8, 5))
plt.hist(
    ratings32['rating'],
    bins=9,
    color='darkslategrey',
    edgecolor='black',   # border color
    linewidth=1.0        # border thickness
)
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.title("Rating Distribution for MovieLens32M")
plt.tight_layout()
plt.grid(False)
plt.show()


# In[36]:


#Interactions per User / Movie


user_activity = ratings100k.groupby('userId').size()

plt.figure(figsize=(8, 5))
plt.hist(user_activity, bins=50, edgecolor='black',color='royalblue' )
plt.xlabel("Ratings per User")
plt.ylabel("Number of Users")
plt.title("User Activity Distribution for MovieLens100k")
plt.grid(False)
plt.yscale('log')
plt.show()


# In[37]:


user_activity = ratings32.groupby('userId').size()

plt.figure(figsize=(8, 5))
plt.hist(user_activity, bins=50, edgecolor='black',color='darkslategrey' )
plt.xlabel("Ratings per User")
plt.ylabel("Number of Users")
plt.title("User Activity Distribution for MovieLens32M")
plt.grid(False)
plt.yscale('log')
plt.show()


# In[39]:


movie_popularity = ratings100k.groupby('movieId').size()

plt.figure(figsize=(8, 5))
plt.hist(movie_popularity, bins=50, edgecolor='black',color='royalblue' )
plt.xlabel("Ratings per Movie")
plt.ylabel("Number of Movies")
plt.title("Movie Popularity Distribution for MovieLens100k")
plt.grid(False)
plt.yscale('log')
plt.show()


# In[40]:


movie_popularity = ratings32.groupby('movieId').size()

plt.figure(figsize=(8, 5))
plt.hist(movie_popularity, bins=50, edgecolor='black',color='darkslategrey' )
plt.xlabel("Ratings per Movie")
plt.ylabel("Number of Movies")
plt.title("Movie Popularity Distribution for MovieLens32M")
plt.grid(False)
plt.yscale('log')
plt.show()


# In[3]:


from movielens_visualizations1 import generate_full_eda_report
import pandas as pd

# Load YOUR data
ratings = pd.read_csv('./ml-latest-small/ratings.csv')
movies = pd.read_csv('./ml-latest-small/movies.csv')

# Generate ALL visualizations at once!
generate_full_eda_report(
    ratings, 
    movies, 
    dataset_name='MovieLens 100k',
    output_dir='./my_figures/'
)


# In[19]:


plt.figure(figsize=(8, 6))

genre_counts.sort_values(ascending=True).plot(
    kind='barh',
    color='royalblue',
    edgecolor='black',
    linewidth=1.0,
    width=0.7   # 
)

plt.xlabel("Number of Movies")
plt.ylabel("Genre")
plt.title("Distribution of Movie Genres for MovieLens100k")

plt.tight_layout()
plt.show()


# In[21]:


plt.figure(figsize=(8, 6))

genre2_counts.sort_values(ascending=True).plot(
    kind='barh',
    color='darkslategrey',
    edgecolor='black',
    linewidth=1.0,
    width=0.7   # 
)

plt.xlabel("Number of Movies")
plt.ylabel("Genre")
plt.title("Distribution of Movie Genres for MovieLens100k")

plt.tight_layout()
plt.show()


# In[6]:


results100k = pd.read_csv('./full_pipeline_results.csv')
results32M = pd.read_csv('./large_dataset_results.csv')

results100k.head()
results32M.head()


# In[37]:


import os
import matplotlib.pyplot as plt

def plot_metric_by_split(
    df,
    metric,
    split,
    save_dir="figures",
    figsize=(8, 6)
):
    """
    Saves and displays a horizontal bar plot for a given metric and split.
    """

    # Create output directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)

    subset = (
        df[df['split'] == split]
        .sort_values(metric, ascending=True)
    )

    plt.figure(figsize=figsize)

    subset.plot(
        x='model',
        y=metric,
        kind='barh',
        legend=False,
        color='royalblue',
        #color='darkslategrey',
        edgecolor='black',
        width=0.8
    )

    plt.xlabel(metric.upper())
    plt.ylabel("Model")
    plt.title(f"{metric.upper()} by Model ({split} Split)")

    ax = plt.gca()
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(False)

    plt.tight_layout()

    # ---- Save figure ----
    filename = f"ml100k_{metric}_{split.lower()}.png"
    #filename = f"ml32M_{metric}_{split.lower()}.png"
    filepath = os.path.join(save_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


# In[38]:


df = results100k
splits = ["temporal", "random_same", "random_all"]


for split in splits:
    plot_metric_by_split(df, metric="ndcg", split=split)

for split in splits:
    plot_metric_by_split(df, metric="precision", split=split)


# In[36]:


df = results32M
splits = ["temporal", "random_same", "random_all"]


for split in splits:
    plot_metric_by_split(df, metric="ndcg", split=split)

for split in splits:
    plot_metric_by_split(df, metric="precision", split=split)


# In[39]:


compare_size =  pd.read_csv('./sml_to_largedata.csv')
compare_size


# In[42]:


import os
import matplotlib.pyplot as plt

def plot_delta_metric_by_split(
    df,
    metric,
    split,
    save_dir="figures_delta",
    figsize=(8, 6)
):
    """
    Plots and saves a horizontal bar chart for delta metrics (NDCG / Recall).
    """

    os.makedirs(save_dir, exist_ok=True)

    subset = (
        df[df['split'] == split]
        .sort_values(metric, ascending=True)
    )

    plt.figure(figsize=figsize)

    bars = plt.barh(
        subset['Model'],
        subset[metric],
        color='steelblue',
        edgecolor='black'
    )

    # Zero reference line (critical for delta plots)
    plt.axvline(0, color='black', linestyle='--', linewidth=1)

    plt.xlabel(f"Δ {metric}")
    plt.ylabel("Model")
    plt.title(f"Δ {metric} by Model ({split} Split)")

    ax = plt.gca()
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(False)

    plt.tight_layout()

    filename = f"delta_{metric.lower()}_{split.lower()}.png"
    plt.savefig(
        os.path.join(save_dir, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# In[43]:


splits = compare_size['split'].unique()
metrics = ['NDCG', 'Recall']

for split in splits:
    for metric in metrics:
        plot_delta_metric_by_split(df, metric=metric, split=split)


# In[ ]:




