import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import random
import time
from typing import Dict, List, Tuple

# --- CONFIGURAÇÕES ---
SEED = 42
ROUNDS = 50

TEST_SIZE = 0.1
FACTORS = 20
LEARNING_RATE = 0.02
REGULARIZATION = 0.01
ITERATIONS_LOCAL = 30

NUM_CLIENTS_PER_ROUND = 10 
BATCH_SIZE = 128
DECAY = 0.95
N_INPUT_MOVIES = 5
N_RECOMMENDATIONS = 10
MIN_RATING = 3.0

# FUNÇÃO DE TREINO LOCAL 
def sgd_mini_batch_proximal(user_item_matrix, factors, learning_rate, regularization, iterations, batch_size, decay, initial_Q=None, mu=0.0):
    """
    Treino SGD com termo proximal (FedProx).
    NÃO redefine seeds aqui — a semente é gerenciada pelo federated_training para manter ordem determinística.
    """
    num_users, num_items = user_item_matrix.shape
    P = np.random.normal(0, 0.1, (num_users, factors))
    
    # Q inicial (Modelo Local Atual)
    if initial_Q is not None and initial_Q.shape == (num_items, factors):
        Q = initial_Q.copy()
    else:
        Q = np.random.normal(0, 0.1, (num_items, factors))
    
    global_Q_anchor = initial_Q.copy() if initial_Q is not None else Q.copy()

    momentum_P = np.zeros_like(P) 
    momentum_Q = np.zeros_like(Q)
    beta = 0.9
    
    non_zero_indices = np.argwhere(user_item_matrix > 0)
    ratings = user_item_matrix[user_item_matrix > 0]
    
    for epoch in range(iterations):
        if len(non_zero_indices) == 0:
            break
        perm = np.random.permutation(len(non_zero_indices))
        non_zero_indices = non_zero_indices[perm]
        ratings = ratings[perm]
        
        lr = learning_rate * (decay ** epoch)
        
        for batch_start in range(0, len(non_zero_indices), batch_size):
            batch = non_zero_indices[batch_start:batch_start + batch_size]
            batch_ratings = ratings[batch_start:batch_start + batch_size]
            
            i_batch = batch[:, 0]
            j_batch = batch[:, 1]
            
            preds = np.sum(P[i_batch] * Q[j_batch], axis=1)
            errors = batch_ratings - preds
            
            P_grad = np.zeros_like(P) 
            Q_grad = np.zeros_like(Q) 
            
            # Gradientes Padrão 
            np.add.at(P_grad, i_batch, errors[:, None] * Q[j_batch] - regularization * P[i_batch])
            
            # Termo proximal (FedProx)
            proximal_term = mu * (global_Q_anchor[j_batch] - Q[j_batch]) 

            # Gradiente base + Termo Proximal
            np.add.at(Q_grad, j_batch, (errors[:, None] * P[i_batch]) - (regularization * Q[j_batch]) + proximal_term)
            
            momentum_P = beta * momentum_P + (1 - beta) * P_grad
            momentum_Q = beta * momentum_Q + (1 - beta) * Q_grad
            
            P += lr * momentum_P
            Q += lr * momentum_Q
            
    return P, Q

def fed_avg(models, sample_sizes):
    return np.average(models, axis=0, weights=sample_sizes)


def federated_training(user_datasets, global_movie_ids, all_user_ids, mu=1.0, seed=42):
    """
    Treinamento federado (FedProx). Recebe mu e seed para reprodutibilidade.
    - seed: garante que inicialização de global_Q, seleção de clientes e permutações sejam iguais entre execuções.
    """
    # reset para esta execução
    np.random.seed(seed)
    random.seed(seed)

    global_Q = np.random.normal(0, 0.1, (len(global_movie_ids), FACTORS))
    total_start = time.time()
    
    user_data_map = {user_df['userId'].iloc[0]: user_df for user_df in user_datasets}

    for round_idx in range(ROUNDS):
        print(f"\nRodada Federada {round_idx+1}/{ROUNDS}")
        start_time = time.time()

        n_clients_to_select = min(NUM_CLIENTS_PER_ROUND, len(all_user_ids))

        # seleção determinística (por conta do seed acima)
        selected_user_ids = random.sample(list(all_user_ids), n_clients_to_select)
        selected_clients = [user_data_map[uid] for uid in selected_user_ids]
        print(f"Selecionando {len(selected_clients)} clientes para esta rodada...")

        local_models = []
        sample_sizes = []
        
        global_Q_df = pd.DataFrame(global_Q, index=global_movie_ids)

        for user_data in selected_clients:
            num_samples = len(user_data)
            user_item_matrix = user_data.pivot(index='userId', columns='movieId', values='rating').fillna(0)
            movie_ids = user_item_matrix.columns
            user_item_matrix = user_item_matrix.values
            
            client_initial_Q = global_Q_df.reindex(movie_ids).values
            
            # Chamada atualizada com mu passado
            _, local_Q = sgd_mini_batch_proximal(
                user_item_matrix, FACTORS, LEARNING_RATE,
                REGULARIZATION, ITERATIONS_LOCAL, BATCH_SIZE, DECAY,
                initial_Q=client_initial_Q,
                mu=mu
            )
            
            aligned_Q = pd.DataFrame(local_Q, index=movie_ids).reindex(global_movie_ids, fill_value=0).values
            
            local_models.append(aligned_Q)
            sample_sizes.append(num_samples)

        # agrega com FedAvg ponderado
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
    return recommendations.sort_values(ascending=False).head(n_recommendations).index.tolist()

def evaluate_federated(user_datasets, global_Q, global_movie_ids):
    precisions, recalls, f1_scores = [], [], []
    for user_data in user_datasets:
        relevant_movies = user_data[user_data['rating'] >= MIN_RATING]['movieId'].tolist()
        if len(relevant_movies) < N_INPUT_MOVIES + 1: continue
        input_movies = relevant_movies[:N_INPUT_MOVIES]; test_movies = set(relevant_movies[N_INPUT_MOVIES:])
        recommendations = generate_recommendations_sgd(input_movies, global_movie_ids, global_Q, N_RECOMMENDATIONS)
        tp = sum(1 for movie in recommendations if movie in test_movies); fp = N_RECOMMENDATIONS - tp; fn = len(test_movies) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0; recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        precisions.append(precision); recalls.append(recall); f1_scores.append(f1)
    return (len(precisions), np.mean(precisions) if precisions else 0, np.mean(recalls) if recalls else 0, np.mean(f1_scores) if f1_scores else 0)


if __name__ == "__main__":
    print("Carregando dados...")
    all_ratings = pd.read_csv("./ml-latest-small/ratings.csv")
    
    train_users, test_users = train_test_split(all_ratings['userId'].unique(), test_size=TEST_SIZE, random_state=SEED)
    
    train_data = all_ratings[all_ratings['userId'].isin(train_users)]
    test_data = all_ratings[all_ratings['userId'].isin(test_users)]
    
    user_datasets = [train_data[train_data['userId'] == user] for user in train_users]
    user_datasets_test = [test_data[test_data['userId'] == user] for user in test_users]
    global_movie_ids = pd.Index(train_data['movieId'].unique()).sort_values()
    
    print("\nIniciando GRID SEARCH de MU (0.1 -> 20 passo 0.1)")
    mu_values = np.arange(0.1, 20.1, 0.1)

    records = []
    best_mu = None
    best_f1 = -1
    best_precision = 0
    best_recall = 0

    # Loop do grid — cada iteração reinicia a RNG via 'seed' passado para federated_training
    for mu in mu_values:
        print("\n--------------------------------------------------")
        print(f"Testando MU = {mu:.2f}")
        print("--------------------------------------------------")

        # chama o treinamento com mu e com seed fixo para reprodutibilidade
        global_Q, gmids, total_time = federated_training(user_datasets, global_movie_ids, train_users, mu=mu, seed=SEED)

        users_evaluated, precision, recall, f1_score = evaluate_federated(user_datasets_test, global_Q, gmids)

        records.append({
            "mu": mu,
            "users_evaluated": users_evaluated,
            "precision": precision,
            "recall": recall,
            "f1": f1_score,
            "train_time_s": total_time
        })

        print(f"Resultado MU={mu:.2f} -> F1={f1_score:.4f} | P={precision:.4f} | R={recall:.4f}")

        if f1_score > best_f1:
            best_f1 = f1_score
            best_mu = mu
            best_precision = precision
            best_recall = recall
            print(f">>> Novo melhor MU encontrado: {best_mu:.2f} (F1={best_f1:.4f})")

    # final
    results_df = pd.DataFrame(records)
    print("\n\n=== GRID SEARCH FINALIZADO ===")
    print(f"Melhor MU (por F1): {best_mu:.3f}")
    print(f"F1: {best_f1:.4f} | Precision: {best_precision:.4f} | Recall: {best_recall:.4f}")

    # opcional: salvar CSV com todos os resultados
    try:
        results_df.to_csv("grid_search_mu_results.csv", index=False)
        print("Resultados salvos para: grid_search_mu_results.csv")
    except Exception as e:
        print("Falha ao salvar CSV:", e)
