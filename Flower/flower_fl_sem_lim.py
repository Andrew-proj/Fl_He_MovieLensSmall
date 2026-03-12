import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import random
import time
from typing import Dict, List, Tuple

import flwr as fl
from flwr.common import Metrics, NDArrays, Scalar

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

TEST_SIZE = 0.1
FACTORS = 20
LEARNING_RATE = 0.02
REGULARIZATION = 0.01
ITERATIONS_LOCAL = 30
ROUNDS = 50
CLIENTS_PER_ROUND = 0.2
BATCH_SIZE = 128
DECAY = 0.95
N_INPUT_MOVIES = 5
N_RECOMMENDATIONS = 10
MIN_RATING = 3.0


def sgd_mini_batch_fast(user_item_matrix, factors, learning_rate, regularization, iterations, batch_size, decay, initial_Q=None):
    num_users, num_items = user_item_matrix.shape
    
    P = np.random.normal(0, 0.1, (num_users, factors))
    
    if initial_Q is not None and initial_Q.shape == (num_items, factors):
        Q = initial_Q.copy()
    else:
        Q = np.random.normal(0, 0.1, (num_items, factors))

    momentum_P = np.zeros_like(P)
    momentum_Q = np.zeros_like(Q)
    beta = 0.9

    non_zero_indices = np.argwhere(user_item_matrix > 0)
    ratings = user_item_matrix[user_item_matrix > 0]

    for epoch in range(iterations):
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

            np.add.at(P_grad, i_batch, errors[:, None] * Q[j_batch] - regularization * P[i_batch])
            np.add.at(Q_grad, j_batch, errors[:, None] * P[i_batch] - regularization * Q[j_batch])

            momentum_P = beta * momentum_P + (1 - beta) * P_grad
            momentum_Q = beta * momentum_Q + (1 - beta) * Q_grad

            P += lr * momentum_P
            Q += lr * momentum_Q

    return P, Q


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid: str, user_data: pd.DataFrame, global_movie_ids: pd.Index):
        self.cid = cid
        self.user_data = user_data
        self.global_movie_ids = global_movie_ids
        
        # Cria a matriz local de user-item
        self.user_item_matrix = self.user_data.pivot(index='userId', columns='movieId', values='rating').fillna(0) 

        self.local_movie_ids = self.user_item_matrix.columns #IDs dos filmes locais
        self.user_item_matrix = self.user_item_matrix.values #matriz PD para numpy array
        
        # O Q do cliente será definido pelo servidor
        self.Q = None

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return [self.Q if self.Q is not None else np.zeros((len(self.local_movie_ids), FACTORS))] # Retorna o Q local (ou zeros se não definido) 

    def set_parameters(self, parameters: NDArrays) -> None:
        global_Q_df = pd.DataFrame(parameters[0], index=self.global_movie_ids) #converte para DataFrame pandas
        self.Q = global_Q_df.reindex(self.local_movie_ids).values #armazena o Q alinhado localmente

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        print(f"Cliente {self.cid}: Treinando...")
        self.set_parameters(parameters)
        
        # Treina o modelo localmente usando a matriz Q recebida
        _, local_Q = sgd_mini_batch_fast(
            self.user_item_matrix, FACTORS, LEARNING_RATE,
            REGULARIZATION, ITERATIONS_LOCAL, BATCH_SIZE, DECAY, initial_Q=self.Q
        )

        # Alinhar o Q local treinado ao conjunto global de filmes, para preencher com zeros os filmes ausentes
        aligned_Q = pd.DataFrame(local_Q, index=self.local_movie_ids).reindex(self.global_movie_ids, fill_value=0.0).values
        
        return [aligned_Q], self.user_item_matrix.size, {} # Retorna o Q alinhado, número de amostras (peso) e métricas vazias


def generate_recommendations_sgd(input_movies, global_movie_ids, Q, n_recommendations):
    valid_input_movies = [m for m in input_movies if m in global_movie_ids]
    user_vector = np.zeros(len(global_movie_ids))
    for movie_id in valid_input_movies:
        col_idx = global_movie_ids.get_loc(movie_id)
        user_vector[col_idx] = 1
    user_vector_factors = np.dot(user_vector, Q)
    recommendations = np.dot(user_vector_factors, Q.T)
    recommendations = pd.Series(recommendations, index=global_movie_ids)
    recommendations[valid_input_movies] = -np.inf
    return recommendations.sort_values(ascending=False).head(n_recommendations).index.tolist()

def evaluate_model(global_Q: np.ndarray, test_data: pd.DataFrame, global_movie_ids: pd.Index):
    user_datasets_test = [test_data[test_data['userId'] == user] for user in test_data['userId'].unique()]
    precisions, recalls, f1_scores = [], [], []

    for user_data in user_datasets_test:
        relevant_movies = user_data[user_data['rating'] >= MIN_RATING]['movieId'].tolist()
        if len(relevant_movies) < N_INPUT_MOVIES + 1:
            continue
        input_movies = relevant_movies[:N_INPUT_MOVIES]
        test_movies = set(relevant_movies[N_INPUT_MOVIES:])
        recommendations = generate_recommendations_sgd(input_movies, global_movie_ids, global_Q, N_RECOMMENDATIONS)
        
        tp = sum(1 for movie in recommendations if movie in test_movies)
        fp = N_RECOMMENDATIONS - tp
        fn = len(test_movies) - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    precision_avg = np.mean(precisions) if precisions else 0
    recall_avg = np.mean(recalls) if recalls else 0
    f1_avg = np.mean(f1_scores) if f1_scores else 0
    
    return len(precisions), precision_avg, recall_avg, f1_avg
    
def get_evaluate_fn(test_data: pd.DataFrame, global_movie_ids: pd.Index) -> callable: # Função de avaliação para o servidor, que será usada pelo flower

    # Função de avaliação que o servidor usará, pois não podemos chamar evaluate_model diretamente
    def evaluate(server_round: int, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, Dict[str, Scalar]]:
        global_Q = parameters[0]
        users_evaluated, precision, recall, f1_score = evaluate_model(global_Q, test_data, global_movie_ids)
        
        print(f"Avaliação na Rodada {server_round}:")
        print(f"  Usuários avaliados: {users_evaluated}")
        print(f"  Precisão Média: {precision:.4f}")
        print(f"  Recall Médio: {recall:.4f}")
        print(f"  F1-Score Médio: {f1_score:.4f}")

        return 0.0, {"precision": precision, "recall": recall, "f1_score": f1_score}
    
    return evaluate


if __name__ == "__main__":
    print("Carregando e preparando os dados...")
    all_ratings = pd.read_csv("./ml-latest-small/ratings.csv")
    
    train_users, test_users_ids = train_test_split(
        all_ratings['userId'].unique(), test_size=TEST_SIZE, random_state=SEED
    )
    
    train_data = all_ratings[all_ratings['userId'].isin(train_users)] 
    test_data = all_ratings[all_ratings['userId'].isin(test_users_ids)]
    
    user_datasets = {user_id: train_data[train_data['userId'] == user_id] for user_id in train_users} #dicionário de dados dos usuários
    global_movie_ids = pd.Index(train_data['movieId'].unique()).sort_values()

    # Função que cria os clientes que o Flower vai usar
    def client_fn(cid: str) -> FlowerClient:
        user_id = train_users[int(cid)]
        user_data_client = user_datasets[user_id]
        return FlowerClient(cid, user_data_client, global_movie_ids)

    
    initial_global_Q = np.random.normal(0, 0.1, (len(global_movie_ids), FACTORS))
    initial_parameters = fl.common.ndarrays_to_parameters([initial_global_Q]) # Parâmetros iniciais do servidor, convertidos para o formato do Flower

    # Cria a função de avaliação
    evaluate_fn = get_evaluate_fn(test_data, global_movie_ids)

    # Define a estratégia FedAvg com a função de avaliação 
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=CLIENTS_PER_ROUND,          # Fração de clientes a treinar
        min_fit_clients=max(1, int(len(train_users) * CLIENTS_PER_ROUND)), # Mínimo de clientes para treinar
        min_available_clients=len(train_users), # Total de clientes disponíveis
        evaluate_fn=evaluate_fn,                 # Função de avaliação 
        initial_parameters=initial_parameters,   # Parâmetros iniciais
    )

    print("\nIniciando simulação de treinamento federado com Flower...")
    start_time = time.time()
    
    # Inicia a simulação (comum o flower gerar ids de sessão ou execução, podendo gerar chamadas fantasmas do random dentro do flower, ou utilizando a lib uuid para gerar ids únicos e aleatórios)
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=len(train_users),
        config=fl.server.ServerConfig(num_rounds=ROUNDS),
        strategy=strategy,
    )

    total_time = time.time() - start_time
    print("\nSimulação de treinamento federado concluída!")
    print(f"Tempo total: {total_time / 60:.2f} minutos ({total_time:.2f} segundos)")

    # Imprime os resultados finais das métricas
    print("\nResultados Finais da Avaliação Federada:")

    # Pega a métrica da última rodada
    final_precision = history.metrics_centralized['precision'][-1][1]
    final_recall = history.metrics_centralized['recall'][-1][1]
    final_f1_score = history.metrics_centralized['f1_score'][-1][1]
    
    print(f"Precisão média final federada@{N_RECOMMENDATIONS}: {final_precision:.3f}")
    print(f"Recall médio final federado@{N_RECOMMENDATIONS}: {final_recall:.3f}")
    print(f"F1-score médio final federado@{N_RECOMMENDATIONS}: {final_f1_score:.3f}")