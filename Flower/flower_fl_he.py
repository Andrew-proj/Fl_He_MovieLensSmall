import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import random
import time
from typing import Dict, List, Tuple, Optional, Union

import flwr as fl
from flwr.common import Metrics, NDArrays, Scalar, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.common.typing import FitIns, FitRes

import tenseal as ts

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

TEST_SIZE = 0.1
FACTORS = 20
LEARNING_RATE = 0.02
REGULARIZATION = 0.01
ITERATIONS_LOCAL = 30
ROUNDS = 50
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
    
def get_evaluate_fn(test_data: pd.DataFrame, global_movie_ids: pd.Index) -> callable:
    def evaluate(server_round: int, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, Dict[str, Scalar]]:
        global_Q = parameters[0]
        users_evaluated, precision, recall, f1_score = evaluate_model(global_Q, test_data, global_movie_ids)
        print(f"Avaliação na Rodada {server_round}:")
        print(f"  Usuários avaliados: {users_evaluated}")
        print(f"  Precisão Média: {precision:.4f}")
        print(f"  Recall Médio: {recall:.4f}")
        print(f"  F1-Score Médio: {f1_score:.4f}")
        return 0.0, {"precision": precision, "recall": recall, "f1_score": f1_score}
    return evaluate


def create_tenseal_context():
    """Cria o contexto CKKS com chave secreta (usado pelo servidor)."""
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60]
    )
    context.global_scale = 2**40
    context.generate_galois_keys()
    return context


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid: str, user_data: pd.DataFrame, global_movie_ids: pd.Index):
        self.cid = cid
        self.user_data = user_data
        self.global_movie_ids = global_movie_ids
        
        self.user_item_matrix = self.user_data.pivot(index='userId', columns='movieId', values='rating').fillna(0) 
        self.local_movie_ids = self.user_item_matrix.columns
        self.user_item_matrix = self.user_item_matrix.values
        
        self.Q = None
        self.public_context = None # O cliente armazena o contexto público

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        # Não é usado no fluxo principal de HE
        return [np.zeros((1, FACTORS))] 

    def set_parameters(self, parameters: NDArrays) -> None:
        # Recebe o Q global (plaintext)
        global_Q_df = pd.DataFrame(parameters[0], index=self.global_movie_ids)
        self.Q = global_Q_df.reindex(self.local_movie_ids).values

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        print(f"Cliente {self.cid}: Treinando...")
        
        # Recebe o Q global (plaintext)
        self.set_parameters(parameters) 
        
        # Recebe o contexto público de HE e o carrega
        if self.public_context is None:
            serialized_context = config["he_context"]
            self.public_context = ts.context_from(serialized_context)

        # Treina localmente 
        _, local_Q = sgd_mini_batch_fast(
            self.user_item_matrix, FACTORS, LEARNING_RATE,
            REGULARIZATION, ITERATIONS_LOCAL, BATCH_SIZE, DECAY, initial_Q=self.Q
        )

        # Alinha o Q local 
        aligned_Q = pd.DataFrame(local_Q, index=self.local_movie_ids).reindex(self.global_movie_ids, fill_value=0.0).values
        
        # Criptografa o Q alinhado 
        print(f"Cliente {self.cid}: Criptografando parâmetros...")
        flat_q = aligned_Q.flatten().tolist()
        enc_model = ts.ckks_vector(self.public_context, flat_q)
        
        # Serializa e envia como bytes (Necessário para Flower)
        serialized_payload = enc_model.serialize()
        payload_array = np.frombuffer(serialized_payload, dtype=np.uint8)
        
        # Retorna o payload criptografado
        return [payload_array], self.user_item_matrix.size, {}

# Estratégia do Servidor
class FedAvgHE(fl.server.strategy.FedAvg):
    def __init__(
        self,
        server_context: ts.Context,
        global_movie_ids: pd.Index,
        *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        
        # Servidor guarda o contexto com chave privada 
        self.server_context = server_context
        self.global_movie_ids = global_movie_ids
        
        # Servidor prepara o contexto público para enviar aos clientes
        self.public_context_bytes = server_context.serialize(save_secret_key=False)

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        
        # Pega a lista de clientes do FedAvg
        client_config_pairs = super().configure_fit(server_round, parameters, client_manager)
        
        # Adiciona o contexto público de HE na config de cada cliente
        for _, fit_ins in client_config_pairs:
            fit_ins.config["he_context"] = self.public_context_bytes
            
        return client_config_pairs

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        
        if not results:
            return None, {}

        print("Servidor: Iniciando agregação criptografada...")
        
        enc_sum = None
        total_samples = 0

        for _, fit_res in results:
            # Pega o peso (nº de amostras)
            weight = float(fit_res.num_examples)
            
            # Reverte o truque: np.array -> bytes
            payload_array = parameters_to_ndarrays(fit_res.parameters)[0]
            serialized_payload = payload_array.tobytes()
            
            # Deserializa para um CKKSTensor (ainda criptografado)
            enc_model = ts.ckks_vector_from(self.server_context, serialized_payload)
            
            # Agregação ponderada homomórfica 
            if enc_sum is None:
                enc_sum = enc_model * weight
            else:
                enc_sum += enc_model * weight
            
            total_samples += weight

        if enc_sum is None:
            return None, {}
            
        # Média ponderada homomórfica
        enc_mean = enc_sum * (1.0 / total_samples)
        
        # Descriptografa com a chave privada
        print("Servidor: Descriptografando a média global...")
        try:
            decrypted_flat = np.array(enc_mean.decrypt(secret_key=self.server_context.secret_key()))
        except Exception as e:
            print(f"Servidor: ERRO na descriptografia: {e}. Retornando parâmetros anteriores.")
            return self.initial_parameters, {} # Retorna os params da rodada anterior

        # Remodela para a forma original da matriz Q
        shape = (len(self.global_movie_ids), FACTORS)
        new_global_Q = decrypted_flat.reshape(shape).astype(np.float64)

        print("Servidor: Agregação concluída.")
        
        # Converte de volta para o formato de parâmetros do Flower
        return ndarrays_to_parameters([new_global_Q]), {}



if __name__ == "__main__":
    print("Carregando e preparando os dados...")
    all_ratings = pd.read_csv("./ml-latest-small/ratings.csv")
    
    train_users, test_users_ids = train_test_split(
        all_ratings['userId'].unique(), test_size=TEST_SIZE, random_state=SEED
    )
    
    train_data = all_ratings[all_ratings['userId'].isin(train_users)] 
    test_data = all_ratings[all_ratings['userId'].isin(test_users_ids)]
    
    user_datasets = {user_id: train_data[train_data['userId'] == user_id] for user_id in train_users}
    global_movie_ids = pd.Index(train_data['movieId'].unique()).sort_values()

    # Função de criação de cliente 
    def client_fn(cid: str) -> fl.client.Client:
        user_id = train_users[int(cid)]
        user_data_client = user_datasets[user_id]
        return FlowerClient(cid, user_data_client, global_movie_ids).to_client()

    # Parâmetros iniciais (Q global)
    initial_global_Q = np.random.normal(0, 0.1, (len(global_movie_ids), FACTORS))
    initial_parameters = fl.common.ndarrays_to_parameters([initial_global_Q])

    # Função de avaliação do servidor
    evaluate_fn = get_evaluate_fn(test_data, global_movie_ids)

    # Servidor cria o contexto 
    print("\nCriando contexto de Criptografia Homomórfica (HE) FORTE...")
    server_context = create_tenseal_context() # Usa os parâmetros fortes
    print("Contexto HE criado.")
    
    
    NUM_CLIENTS_PARA_SIMULACAO = 10
    
    print(f"\nAVISO: Rodando com um número fixo de {NUM_CLIENTS_PARA_SIMULACAO} clientes/rodada.")
    print("Isso é para evitar o travamento em 32GB de RAM.")

    # Define a estratégia HE 
    strategy = FedAvgHE(
        server_context=server_context,
        global_movie_ids=global_movie_ids,
        
        fraction_fit=0.0, 
        min_fit_clients=NUM_CLIENTS_PARA_SIMULACAO, # Número fixo
        
        min_available_clients=len(train_users), # Total de clientes
        evaluate_fn=evaluate_fn,
        initial_parameters=initial_parameters,
    )
 

    print("\nIniciando simulação de treinamento federado (Modo 32GB)...")
    start_time = time.time()
    
    # Inicia a simulação do Flower
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=len(train_users),
        config=fl.server.ServerConfig(num_rounds=ROUNDS), # Rodadas originais
        strategy=strategy,
    )

    total_time = time.time() - start_time
    print("\nSimulação de treinamento federado (com HE) concluída!")
    print(f"Tempo total: {total_time / 60:.2f} minutos ({total_time:.2f} segundos)")

    print("\nResultados Finais da Avaliação Federada:")
    if 'precision' in history.metrics_centralized and history.metrics_centralized['precision']:
        final_precision = history.metrics_centralized['precision'][-1][1]
        final_recall = history.metrics_centralized['recall'][-1][1]
        final_f1_score = history.metrics_centralized['f1_score'][-1][1]
        print(f"Precisão média final federada@{N_RECOMMENDATIONS}: {final_precision:.3f}")
        print(f"Recall médio final federada@{N_RECOMMENDATIONS}: {final_recall:.3f}")
        print(f"F1-score médio final federada@{N_RECOMMENDATIONS}: {final_f1_score:.3f}")
    else:
        print("Métricas de avaliação não encontradas no histórico.")