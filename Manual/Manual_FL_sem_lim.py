import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import random
import time


SEED = 42

ROUNDS = 50

np.random.seed(SEED)
random.seed(SEED)

TEST_SIZE = 0.1
FACTORS = 20
LEARNING_RATE = 0.02
REGULARIZATION = 0.01
ITERATIONS_LOCAL = 30
CLIENTS_PER_ROUND = 0.2
BATCH_SIZE = 128
DECAY = 0.95
N_INPUT_MOVIES = 5
N_RECOMMENDATIONS = 10
MIN_RATING = 3.0

def sgd_mini_batch_fast(user_item_matrix, factors, learning_rate, regularization, iterations, batch_size, decay, initial_Q=None):
    num_users, num_items = user_item_matrix.shape
    P = np.random.normal(0, 0.1, (num_users, factors)) #matriz de fatores de usuários
    
    # Inicia Q a partir do modelo global
    if initial_Q is not None and initial_Q.shape == (num_items, factors):
        Q = initial_Q.copy()
    else:
        Q = np.random.normal(0, 0.1, (num_items, factors)) #matriz de fatores de itens (inicializada aleatoriamente em distribuição normal com média 0 e desvio padrão 0.1)
        
    momentum_P = np.zeros_like(P) 
    momentum_Q = np.zeros_like(Q)
    beta = 0.9
    
    non_zero_indices = np.argwhere(user_item_matrix > 0) #coordenadas dos ratings não nulos
    ratings = user_item_matrix[user_item_matrix > 0] #valores dos ratings não nulos
    
    for epoch in range(iterations):
        perm = np.random.permutation(len(non_zero_indices)) #embaralha os índices
        non_zero_indices = non_zero_indices[perm] #reordena os índices
        ratings = ratings[perm] #reordena os ratings
        
        lr = learning_rate * (decay ** epoch) #taxa de aprendizado com decaimento
        
        for batch_start in range(0, len(non_zero_indices), batch_size): #itera sobre os mini-batches
            batch = non_zero_indices[batch_start:batch_start + batch_size] #índices do mini-batch
            batch_ratings = ratings[batch_start:batch_start + batch_size] #ratings do mini-batch
            
            i_batch = batch[:, 0] #índices dos usuários no mini-batch
            j_batch = batch[:, 1] #índices dos itens no mini-batch
            
            preds = np.sum(P[i_batch] * Q[j_batch], axis=1) #predições do mini-batch (produto escalar do vetor usuário e item)
            errors = batch_ratings - preds #erros do mini-batch (rating real - predição)
            
            P_grad = np.zeros_like(P) 
            Q_grad = np.zeros_like(Q) 
            
            np.add.at(P_grad, i_batch, errors[:, None] * Q[j_batch] - regularization * P[i_batch]) #gradiente para P
            np.add.at(Q_grad, j_batch, errors[:, None] * P[i_batch] - regularization * Q[j_batch]) #gradiente para Q
            
            momentum_P = beta * momentum_P + (1 - beta) * P_grad #atualiza momentum para P
            momentum_Q = beta * momentum_Q + (1 - beta) * Q_grad #atualiza momentum para Q
            
            P += lr * momentum_P #atualiza P
            Q += lr * momentum_Q #atualiza Q
            
    return P, Q

def fed_avg(models, sample_sizes):
    return np.average(models, axis=0, weights=sample_sizes) #média ponderada dos modelos locais


def federated_training(user_datasets, global_movie_ids, all_user_ids):
    global_Q = np.random.normal(0, 0.1, (len(global_movie_ids), FACTORS))
    total_start = time.time()
    
    # Cria um mapa de busca de userId
    user_data_map = {user_df['userId'].iloc[0]: user_df for user_df in user_datasets}

    for round_idx in range(ROUNDS):
        print(f"\nRodada Federada {round_idx+1}/{ROUNDS}")
        start_time = time.time()

        # Sorteia aleatoriamente os clientes em cada rodada
        n_clients_to_select = max(1, int(len(all_user_ids) * CLIENTS_PER_ROUND)) # Garante que pelo menos 1 cliente seja selecionado, mesmo que CLIENTS_PER_ROUND seja muito pequeno

        selected_user_ids = random.sample(list(all_user_ids), n_clients_to_select) #escolhe os IDs dos usuários
        selected_clients = [user_data_map[uid] for uid in selected_user_ids] #obtém os dados dos usuários selecionados
        print(f"Selecionando {len(selected_clients)} clientes para esta rodada...")


        local_models = []
        sample_sizes = []
        
        global_Q_df = pd.DataFrame(global_Q, index=global_movie_ids) #converte global_Q (numpy) para DataFrame pandas

        for user_data in selected_clients:
            num_samples = len(user_data) #número de ratings do cliente
            user_item_matrix = user_data.pivot(index='userId', columns='movieId', values='rating').fillna(0) #matriz usuário-item
            movie_ids = user_item_matrix.columns #IDs dos filmes do cliente
            user_item_matrix = user_item_matrix.values #matriz usuário-item como numpy array
            
            client_initial_Q = global_Q_df.reindex(movie_ids).values #alinha global_Q com os filmes do cliente
            
            _, local_Q = sgd_mini_batch_fast( #chamada do treinamento local
                user_item_matrix, FACTORS, LEARNING_RATE,
                REGULARIZATION, ITERATIONS_LOCAL, BATCH_SIZE, DECAY,
                initial_Q=client_initial_Q
            )
            
            aligned_Q = pd.DataFrame(local_Q, index=movie_ids).reindex(global_movie_ids, fill_value=0).values #alinha local_Q com os filmes globais
            
            local_models.append(aligned_Q)
            sample_sizes.append(num_samples) #adiciona o número de avaliações do cliente (para média ponderada)

        global_Q = fed_avg(local_models, sample_sizes)
        round_time = time.time() - start_time
        print(f"Rodada {round_idx+1} concluída em {round_time:.2f}s")

    total_time = time.time() - total_start
    print(f"\nTempo total de treinamento federado: {total_time/60:.2f} minutos ({total_time:.2f} segundos)")
    return global_Q, pd.Index(global_movie_ids), total_time


def generate_recommendations_sgd(input_movies, global_movie_ids, Q, n_recommendations=10):
    valid_input_movies = [m for m in input_movies if m in global_movie_ids] 
    if not valid_input_movies: return []
    user_vector = np.zeros(len(global_movie_ids))
    for movie_id in valid_input_movies: 
        col_idx = global_movie_ids.get_loc(movie_id) 
        user_vector[col_idx] = 1
    user_vector_factors = np.dot(user_vector, Q)
    recommendations = np.dot(user_vector_factors, Q.T)
    recommendations = pd.Series(recommendations, index=global_movie_ids)
    recommendations[valid_input_movies] = -np.inf
    return recommendations.sort_values(ascending=False).head(n_recommendations).index.tolist() #retorna os IDs dos filmes recomendados, ordenados por pontuação, excluindo os filmes de entrada

def evaluate_federated(user_datasets, global_Q, global_movie_ids):
    precisions, recalls, f1_scores = [], [], []
    for user_data in user_datasets:
        relevant_movies = user_data[user_data['rating'] >= MIN_RATING]['movieId'].tolist()
        if len(relevant_movies) < N_INPUT_MOVIES + 1: continue #pula usuários com poucos filmes relevantes
        input_movies = relevant_movies[:N_INPUT_MOVIES]; test_movies = set(relevant_movies[N_INPUT_MOVIES:])
        recommendations = generate_recommendations_sgd(input_movies, global_movie_ids, global_Q, N_RECOMMENDATIONS)
        tp = sum(1 for movie in recommendations if movie in test_movies); fp = N_RECOMMENDATIONS - tp; fn = len(test_movies) - tp #verdadeiros positivos, falsos positivos e falsos negativos
        precision = tp / (tp + fp) if (tp + fp) else 0; recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        precisions.append(precision); recalls.append(recall); f1_scores.append(f1)
    return (len(precisions), np.mean(precisions) if precisions else 0, np.mean(recalls) if recalls else 0, np.mean(f1_scores) if f1_scores else 0)


if __name__ == "__main__":
    print("Carregando dados...")
    all_ratings = pd.read_csv("./ml-latest-small/ratings.csv")
    
    train_users, test_users = train_test_split(all_ratings['userId'].unique(), test_size=TEST_SIZE, random_state=SEED)
    
    train_data = all_ratings[all_ratings['userId'].isin(train_users)] # filtra os dados de treinamento para incluir apenas os usuários selecionados para treinamento
    test_data = all_ratings[all_ratings['userId'].isin(test_users)] # filtra os dados de teste para incluir apenas os usuários selecionados para teste
    
    user_datasets = [train_data[train_data['userId'] == user] for user in train_users] # cria uma lista de DataFrames, onde cada DataFrame contém os ratings de um usuário específico (para treinamento)
    global_movie_ids = pd.Index(train_data['movieId'].unique()).sort_values() # cria um índice dos IDs de filmes únicos presentes nos dados de treinamento, ordenados para garantir consistência na matriz de fatores Q
    
    print("\nIniciando treinamento federado...")

    global_Q, global_movie_ids, total_time = federated_training(user_datasets, global_movie_ids, train_users)

    print("\nAvaliando modelo federado...")
    user_datasets_test = [test_data[test_data['userId'] == user] for user in test_users]
    users_evaluated, precision, recall, f1_score = evaluate_federated(user_datasets_test, global_Q, global_movie_ids)

    print(f"\nUsuários avaliados: {users_evaluated}/{len(test_users)}")
    print(f"Precisão média federada@{N_RECOMMENDATIONS}: {precision:.3f}")
    print(f"Recall médio federado@{N_RECOMMENDATIONS}: {recall:.3f}")
    print(f"F1-score médio federado@{N_RECOMMENDATIONS}: {f1_score:.3f}")
    print(f"Tempo total de treinamento: {total_time/60:.2f} minutos ({total_time:.2f} segundos)")