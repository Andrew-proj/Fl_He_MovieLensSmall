# 🎬 Sistema de recomendação com aprendizado federaldo e criptografia homomórfica

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TenSEAL](https://img.shields.io/badge/TenSEAL-CKKS-FF6B35?style=for-the-badge)
![Flower](https://img.shields.io/badge/Flower-FL%20Framework-56B4BE?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-F7DC6F?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-TCC%20Research-8E44AD?style=for-the-badge)

**Estudo comparativo de estratégias de aprendizado federado para sistemas de recomendação de filmes, combinando FedAvg, FedProx e Criptografia Homomórfica CKKS.**

*Trabalho de Conclusão de Curso — Engenharia Computacional · UFJF*

</div>

---

## 📋 Sumário

- [Visão Geral](#-visão-geral)
- [Arquitetura](#-arquitetura)
- [Experimentos](#-experimentos)
- [Fundamentação Teórica](#-fundamentação-teórica)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Instalação](#-instalação)
- [Como Executar](#-como-executar)
- [Métricas de Avaliação](#-métricas-de-avaliação)
- [Licença](#-licença)

---

## 🔍 Visão Geral

Este projeto implementa e compara **11 configurações de aprendizado federado** para um sistema de recomendação de filmes, explorando três dimensões independentes:

| Dimensão | Opções |
|----------|--------|
| **Framework FL** | Manual (do zero) vs. [Flower (flwr)](https://flower.ai/) |
| **Estratégia de Agregação** | FedAvg vs. FedProx (μ = 18.0) |
| **Camada de Privacidade** | Plaintext vs. Criptografia Homomórfica CKKS (TenSEAL) |

O modelo de recomendação é baseado em **Fatoração de Matrizes com SGD mini-batch e momentum**, treinado no dataset [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/).

### Questões de pesquisa

1. A adição de Criptografia Homomórfica degrada significativamente a qualidade das recomendações?
2. O FedProx melhora a estabilidade de convergência em um cenário altamente non-IID (cada usuário avaliou conjuntos de filmes completamente diferentes)?

---

## 🏗️ Arquitetura

```
┌──────────────────────────────────────────────────────────────┐
│                         SERVIDOR                             │
│                                                              │
│  ┌──────────┐   ┌──────────────┐   ┌───────────────────────┐ │
│  │ Global Q │   │  Agregação   │   │  Contexto HE (sk+pk)  │ │
│  │(shared)  │   │   FedAvg     │   │  (sk nunca sai )      │ │
│  └──────────┘   └──────────────┘   └───────────────────────┘ │
└──────────────────────┬───────────────────────────────────────┘
           Q_global (plaintext) + pk (chave pública)
     ┌─────────────────┼──────────────────────┐
     ▼                 ▼                      ▼
┌─────────┐      ┌─────────┐            ┌─────────┐
│ Cliente │      │ Cliente │    ...     │ Cliente │
│    1    │      │    2    │            │    N    │
│         │      │         │            │         │
│  P₁ 🔒  │      │  P₂ 🔒  │            │  Pₙ 🔒  │
│  Q₁'    │      │  Q₂'    │            │  Qₙ'    │
│  (enc)  │      │  (enc)  │            │  (enc)  │
└─────────┘      └─────────┘            └─────────┘
```

**Decisão de design central:** apenas a matriz de itens **Q** (fatores latentes dos filmes) é compartilhada. A matriz de usuários **P** permanece estritamente local e nunca é transmitida.

---

## 🧪 Experimentos

### Grade completa de experimentos

| Arquivo | Framework | Estratégia | Privacidade | Clientes/Rodada |
|---------|-----------|------------|-------------|-----------------|
| `Manual_FL_sem_lim.py` | Manual | FedAvg | Plaintext | 20% (fração) |
| `Manual_FL2.py` | Manual | FedAvg | Plaintext | 10 (fixo) |
| `Manual_FL3_FedProx.py` | Manual | FedProx (μ=18) | Plaintext | 10 (fixo) |
| `ManualTenseal_sem_lim.py` | Manual | FedAvg | HE (CKKS) | 20% (fração) |
| `ManualTenseal2.py` | Manual | FedAvg | HE (CKKS) | 10 (fixo) |
| `ManualTenseal3_FedProx.py` | Manual | FedProx (μ=18) | HE (CKKS) | 10 (fixo) |
| `flower_fl_sem_lim.py` | Flower | FedAvg | Plaintext | 20% (fração) |
| `flower_fl_2.py` | Flower | FedAvg | Plaintext | 10 (fixo) |
| `flower_fl_3_FedProx.py` | Flower | FedProx (μ=18) | Plaintext | 10 (fixo) |
| `flower_fl_he.py` | Flower | FedAvg | HE (CKKS) | 10 (fixo) |
| `flower_fl_he_FedProx.py` | Flower | FedProx (μ=18) | HE (CKKS) | 10 (fixo) |

---

## 📚 Fundamentação Teórica

### Fatoração de Matrizes

O modelo decompõe a matriz esparsa de avaliações usuário-item **R** (U × I) em duas matrizes densas de fatores latentes:

```
R ≈ P × Qᵀ

P ∈ ℝ^(U×K)  — fatores de usuários  (privado, nunca compartilhado)
Q ∈ ℝ^(I×K)  — fatores de itens     (global, compartilhado via FL)
K = FACTORS = 20
```

A função de perda com regularização L2:

```
L = Σ(rᵢⱼ - pᵢ·qⱼᵀ)² + λ(||P||² + ||Q||²)     λ = 0.01
```

Atualização com SGD mini-batch e momentum (β = 0.9):

```
mₜ = β·mₜ₋₁ + (1-β)·∇L
θₜ₊₁ = θₜ + αₜ·mₜ        αₜ = 0.02 × 0.95^epoch
```

### FedAvg

Média ponderada pelo número de amostras de cada cliente:

```
Q_global = Σ (nᵢ / N) × Qᵢ
```

### FedProx

Adiciona um termo proximal à função objetivo local para controlar o *client drift* em dados non-IID:

```
L_prox = L_local + (μ/2) × ||Q - Q_global||²

Gradiente adicional: μ × (Q_global - Q_local)     μ = 18.0
```

### Criptografia Homomórfica (CKKS)

O esquema CKKS permite operações aritméticas diretamente sobre dados criptografados:

```
Dec(Enc(a) + Enc(b)) = a + b
Dec(Enc(a) * Enc(b)) = a × b
```

Parâmetros usados:

| Parâmetro | Valor |
|-----------|-------|
| `poly_modulus_degree` | 8192 |
| `coeff_mod_bit_sizes` | [60, 40, 40, 60] |
| `global_scale` | 2^40 |

---

## 📁 Estrutura do Projeto

```
RecSys-FL/
│
├── 📂 ml-latest-small/           # Dataset MovieLens (baixar separadamente)
│       └── ratings.csv
│   
│
├── 📂 manual/                     # Implementações sem framework externo
│   ├── Manual_FL_sem_lim.py       # FedAvg · Plaintext · 20% clientes
│   ├── Manual_FL2.py              # FedAvg · Plaintext · 10 clientes fixos
│   ├── Manual_FL3_FedProx.py      # FedProx · Plaintext · 10 clientes fixos
│   ├── ManualTenseal_sem_lim.py   # FedAvg · HE CKKS · 20% clientes
│   ├── ManualTenseal2.py          # FedAvg · HE CKKS · 10 clientes fixos
│   └── ManualTenseal3_FedProx.py  # FedProx · HE CKKS · 10 clientes fixos
│
├── 📂 flower/                     # Implementações com framework Flower
│   ├── flower_fl_sem_lim.py       # FedAvg · Plaintext · 10% clientes
│   ├── flower_fl_2.py             # FedAvg · Plaintext · 10 clientes fixos
│   ├── flower_fl_3_FedProx.py     # FedProx · Plaintext · 10 clientes fixos
│   ├── flower_fl_he.py            # FedAvg · HE CKKS · 10 clientes fixos
│   └── flower_fl_he_FedProx.py    # FedProx · HE CKKS · 10 clientes fixos
│
├── GridSearch_FedProx.py
├── grid_search_mu_results
├── requirements.txt
├── Documentação_técnica.pdf       # Documentação completa com teoria e código
├── requirements.txt
├── LICENSE
└── README.md
```

> **Nota:** o dataset MovieLens não está incluído no repositório por restrições de distribuição. Veja as instruções de instalação abaixo.

---

## ⚙️ Instalação

### Pré-requisitos

- Python 3.9+
- ~8 GB de RAM para experimentos plaintext
- ~32 GB de RAM para experimentos com HE (a cifragem de toda a matriz Q é custosa)

### 1. Clone o repositório

```bash
git clone https://github.com/seu-usuario/Fl_He_MovieLensSmall.git
cd SuaPasta
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

**`requirements.txt`:**
```
numpy
pandas
scikit-learn
flwr
tenseal
```

### 4. Baixe o dataset MovieLens

```bash
# wget
wget https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip -d data/

# ou curl
curl -O https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip -d data/
```

A estrutura esperada após a extração é `data/ml-latest-small/ratings.csv`.

---

## ▶️ Como Executar

Todos os scripts são independentes e auto-contidos. Basta executar diretamente:

```bash
# Baseline — FL Manual FedAvg 
python manual/Manual_FL2.py

# FL Manual com FedProx
python manual/Manual_FL3_FedProx.py

# FL Manual com Criptografia Homomórfica
python manual/ManualTenseal2.py

# FL Manual com HE + FedProx (variante mais completa — manual)
python manual/ManualTenseal3_FedProx.py

# Flower — FedAvg padrão
python flower/flower_fl_2.py

# Flower — FedProx
python flower/flower_fl_3_FedProx.py

# Flower — HE + FedAvg
python flower/flower_fl_he.py

# Flower — HE + FedProx (variante mais completa do projeto)
python flower/flower_fl_he_FedProx.py
```


### Principais hiperparâmetros

Todos os hiperparâmetros ficam no topo de cada arquivo e podem ser ajustados diretamente:

| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| `ROUNDS` | 50 | Número de rodadas federadas |
| `FACTORS` | 20 | Dimensão dos vetores latentes |
| `LEARNING_RATE` | 0.02 | Taxa de aprendizado inicial |
| `ITERATIONS_LOCAL` | 30 | Épocas de SGD local por rodada |
| `MU` | 18.0 | Intensidade do termo proximal (FedProx) |
| `BATCH_SIZE` | 128 | Tamanho do mini-batch |
| `NUM_CLIENTS_PER_ROUND` | 10 | Clientes por rodada (variantes fixas) |

---

## 📊 Métricas de Avaliação

As métricas são calculadas no conjunto de teste (10% dos usuários, separados por usuário — não por rating):

| Métrica | Fórmula | Interpretação |
|---------|---------|---------------|
| **Precisão@10** | TP / (TP + FP) | Capacidade de acertar os postivos sobre toda previsão de positivos |
| **Recall@10** | TP / (TP + FN) | Capacidade de acertar os positivos sobre todos os positivos |
| **F1-Score@10** | 2·P·R / (P+R) | Média harmônica de Precisão e Recall      |

**Protocolo:** os primeiros 5 filmes relevantes (rating ≥ 3.0) são usados como entrada para gerar as recomendações; os demais filmes relevantes do usuário formam o *ground truth*. Usuários com menos de 6 filmes relevantes são excluídos da avaliação.

---

## 🔒 Fluxo de Privacidade (HE + FedProx)

```
SERVIDOR                              CLIENTE
──────────────────────────────────────────────────────────
Gera contexto HE (sk + pk)
Serializa pk (sem sk)    ──────────►  Recebe pk via config
Envia Q_global           ──────────►  Q_local ← Q_global[filmes_locais]
                                      Treina sgd_proximal(Q_local, μ=18)
                                      enc_Q ← CKKS_encrypt(pk, Q_local)
Recebe enc_Qᵢ (i=1..10) ◄──────────  Envia enc_Q (bytes uint8)
enc_sum ← Σ (enc_Qᵢ × nᵢ)
enc_mean ← enc_sum / Σnᵢ
Q_new ← CKKS_decrypt(sk, enc_mean)
Distribui Q_new          ──────────►  próxima rodada...
```

O servidor **nunca acessa** os modelos individuais dos clientes — apenas a média agregada é descriptografada.

---

## 📄 Licença

Este projeto está licenciado sob a **MIT License** — veja o arquivo [LICENSE](LICENSE) para detalhes.

---

## 📎 Referências

- McMahan, B. et al. *Communication-Efficient Learning of Deep Networks from Decentralized Data*. AISTATS, 2017.
- Li, T. et al. *Federated Optimization in Heterogeneous Networks (FedProx)*. MLSys, 2020.
- Cheon, J. H. et al. *Homomorphic Encryption for Arithmetic of Approximate Numbers (CKKS)*. ASIACRYPT, 2017.
- Benaissa, A. et al. *TenSEAL: A Library for Encrypted Tensor Operations Using Homomorphic Encryption*. 2021.
- Harper, F. M. & Konstan, J. A. *The MovieLens Datasets*. ACM TIIS, 2015.

---

<div align="center">
<sub>Desenvolvido como Trabalho de Conclusão de Curso · Engenharia Computacional · UFJF</sub>
</div>
