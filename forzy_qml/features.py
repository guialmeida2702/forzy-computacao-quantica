# -*- coding: utf-8 -*-
"""
FORZY — etapa clássica do pipeline híbrido (módulo compartilhado).

Este módulo é a ÚNICA implementação da extração de características do projeto.
Ele é importado tanto pelos scripts de treinamento (Sprint 2) quanto pelo serviço
de inferência (Sprint 3), de modo que treino e produção usam literalmente o mesmo
código — requisito de governança do modelo e condição para que os pipelines
serializados possam ser desserializados no serviço.

Descritores extraídos por sensor e por janela (8 no total):
  tempo      : média, desvio-padrão, RMS, curtose, inclinação (tendência), amplitude
  frequência : entropia espectral normalizada e fração de energia em alta frequência
"""
from __future__ import annotations

import warnings
import numpy as np
from scipy.stats import kurtosis
from sklearn.base import BaseEstimator, TransformerMixin

# A curtose de uma janela constante (por exemplo, a corrente de partida dentro de
# um mesmo ciclo) é indefinida; o valor é substituído por zero e o aviso do SciPy
# é silenciado para não poluir os registros do serviço.
warnings.filterwarnings("ignore", category=RuntimeWarning)

SENSORES = ["tensao_V", "corrente_A", "temperatura_C", "rotacao_RPM", "vibracao_mm_s",
            "pressao_bar", "eficiencia_pct", "thd_tensao_pct", "corrente_partida_A"]
DESCRITORES = ["media", "desvio", "rms", "curtose", "inclinacao", "amplitude",
               "entropia_espectral", "energia_alta_freq"]
JANELA_PADRAO = 15


def extrair_features(janela) -> np.ndarray:
    """janela: (n, janela, n_sensores) ou (janela, n_sensores) -> (n, n_sensores*8)."""
    W = np.asarray(janela, dtype=float)
    if W.ndim == 2:
        W = W[None, ...]
    _, jan, _ = W.shape
    t_c = np.arange(jan) - (jan - 1) / 2.0
    denom = float(np.sum(t_c ** 2))

    media = W.mean(axis=1)
    desvio = W.std(axis=1)
    rms = np.sqrt((W ** 2).mean(axis=1))
    curt = np.nan_to_num(kurtosis(W, axis=1, fisher=True, bias=False),
                         nan=0.0, posinf=0.0, neginf=0.0)
    incl = np.einsum("t,ntk->nk", t_c, W - media[:, None, :]) / denom
    ampl = W.max(axis=1) - W.min(axis=1)

    Wc = W - media[:, None, :]
    esp = np.abs(np.fft.rfft(Wc, axis=1)) ** 2
    tot = esp.sum(axis=1, keepdims=True)
    p = esp / np.maximum(tot, 1e-12)
    ent = -(p * np.log2(np.maximum(p, 1e-12))).sum(axis=1) / np.log2(esp.shape[1])
    meio = esp.shape[1] // 2
    alta = esp[:, meio:, :].sum(axis=1) / np.maximum(tot[:, 0, :], 1e-12)

    return np.concatenate([media, desvio, rms, curt, incl, ampl, ent, alta], axis=1)


def montar_janela(leituras, janela: int = JANELA_PADRAO) -> np.ndarray:
    """Normaliza uma lista de leituras para uma janela (janela, n_sensores).

    Menos leituras que o tamanho da janela -> a leitura mais antiga é replicada
    (padding causal); mais leituras -> usam-se as `janela` mais recentes.
    """
    X = np.asarray(leituras, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.shape[0] >= janela:
        return X[-janela:]
    faltam = janela - X.shape[0]
    return np.vstack([np.repeat(X[:1], faltam, axis=0), X])


class ExtratorFeaturesClassicas(BaseEstimator, TransformerMixin):
    """Primeira etapa do pipeline híbrido, compatível com scikit-learn.

    Entrada : X com shape (n_amostras, janela * n_sensores) — a janela achatada.
    Saída   : (n_amostras, n_sensores * 8).

    Ser um transformador do scikit-learn permite montar literalmente o pipeline
    especificado pelo enunciado do Sprint 2:
        ExtratorFeaturesClassicas -> ... -> PCA -> QuantumClassifier
    e serializar o objeto inteiro, eliminando qualquer divergência entre o
    pré-processamento de treino e o de inferência.
    """

    def __init__(self, janela: int = JANELA_PADRAO, n_sensores: int = len(SENSORES)):
        self.janela = janela
        self.n_sensores = n_sensores

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        W = X.reshape(X.shape[0], self.janela, self.n_sensores)
        return extrair_features(W)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{d}__{s}" for d in DESCRITORES for s in SENSORES])
