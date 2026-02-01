#!/usr/bin/env python
# coding: utf-8

# Pass pre-tuned hyperparameters from previous run due to time constraint

# In[1]:



from movielens_recommenders_wStatT import run_full_pipeline

# Your previously tuned hyperparameters
my_params = {
    # Matrix Factorization
    'SVD': {
        'n_factors': 100,
        'n_epochs': 15,
        'lr': 0.005,
        'reg': 0.05
    },
    
    # Linear
    'EASE': {'reg': 250},
    
    # Neighborhood
    'UserBasedCF': {'k': 20},
    'ItemBasedCF': {'k': 20},
    
    # Learning to Rank
    'BPR': {
        'n_factors': 64,
        'n_epochs': 50,
        'lr': 0.05,
        'reg': 0.01
    },
    
    # Deep Learning
    'AutoRec': {
        'hidden_dim': 512,
        'n_epochs': 50,
        'lr': 0.001
    },
    'NCF': {
        'embed_dim': 16,
        'n_epochs': 50
    },
    
    # Embedding
    'Item2Vec': {'embed_dim': 64},
    
    # Graph-Based
    'LightGCN': {
        'embed_dim': 64,
        'n_layers': 3,
        'n_epochs': 100,
        'lr': 0.001
    },
    'NGCF': {
        'embed_dim': 64,
        'n_layers': 3,
        'n_epochs': 100,
        'lr': 0.0001
    },
    'SimpleGraphCF': {
        'alpha': 0.85,
        'n_iterations': 10
    },
    
    # Hybrid
    'Hybrid': {'alpha': 0.9}
}

# Run with your params
results, splits, rmse, best_params = run_full_pipeline(
    base_path='./ml-latest-small/',
    split_strategy='all',
    tune_hyperparameters=False,
    pre_tuned_params=my_params,
    run_statistical_tests=True,  # Enable statistical tests
    k=10,                        # Top-k for evaluation
    threshold=4                  # Relevance threshold
)


# ### For large dataset

# In[3]:


from movielens_recommenders_wStatT import run_large_dataset_pipeline

# Pre-tuned params for large dataset (same models as small dataset)
# Note: You can specify fewer epochs/smaller dimensions for faster training
params_32m = {
    # Matrix Factorization
    'SVD': {
        'n_factors': 50,      # Smaller for memory efficiency
        'n_epochs': 15,
        'lr': 0.01,
        'reg': 0.02
    },
    
    # Linear
    'EASE': {'reg': 1000},
    
    # Neighborhood
    'UserBasedCF': {'k': 20},
    'ItemBasedCF': {'k': 20},
    
    # Learning to Rank
    'BPR': {
        'n_factors': 32,      # Smaller for memory efficiency
        'n_epochs': 50,
        'lr': 0.01,
        'reg': 0.001
    },
    
    # Deep Learning
    'AutoRec': {
        'hidden_dim': 512,    # Smaller for memory efficiency
        'n_epochs': 50,
        'lr': 0.001
    },
    'NCF': {
        'embed_dim': 64,
        'n_epochs': 10
    },
    
    # Embedding
    'Item2Vec': {'embed_dim': 64},
    
    # Graph-Based
    'LightGCN': {
        'embed_dim': 64,
        'n_layers': 3,
        'n_epochs': 50,       # Fewer epochs for large dataset
        'lr': 0.001
    },
    'NGCF': {
        'embed_dim': 64,
        'n_layers': 3,
        'n_epochs': 50,
        'lr': 0.0001
    },
    'SimpleGraphCF': {
        'alpha': 0.85,
        'n_iterations': 10
    },
 
    
    # Hybrid
    'Hybrid': {'alpha': 0.9}
}

results, splits, rmse, best_params = run_large_dataset_pipeline(
    base_path='./potential dataset/ml-32m/ml-32m/',
    n_users=1000,
    split_strategy='all',
    tune_hyperparameters=False,
    pre_tuned_params=params_32m,
    run_statistical_tests=True
)


# In[ ]:




