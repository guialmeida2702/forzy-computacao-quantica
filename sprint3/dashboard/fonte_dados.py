# -*- coding: utf-8 -*-
"""
FORZY / Sprint 3 — camada de acesso a dados do dashboard.

O painel do Digital Twin pode obter os diagnósticos de duas formas, com
exatamente a mesma assinatura de funções e o mesmo formato de resposta:

  FORZY_FONTE=api    (padrão) — consome a API REST FastAPI por HTTP. É o modo
                     descrito na arquitetura do Sprint 3, com API e painel
                     como processos independentes.

  FORZY_FONTE=local  — instancia o `MotorInferenciaHibrido` dentro do próprio
                     processo do Streamlit. Necessário em plataformas que
                     executam apenas o aplicativo Streamlit (por exemplo o
                     Streamlit Community Cloud), onde não há um segundo
                     processo servindo a API.

Em ambos os modos os modelos, o código de extração de características e a
lógica de decisão são os mesmos: o modo local apenas remove a camada de
transporte HTTP entre o painel e o motor de inferência.

Variáveis de ambiente reconhecidas:
    FORZY_FONTE   "api" | "local"
    FORZY_API     URL base da API (modo api). Padrão: http://localhost:8000
    FORZY_MODELOS diretório dos artefatos .pkl (modo local)
    FORZY_DADOS   caminho do CSV de simulação (modo local)
    FORZY_BANCO   caminho do SQLite de rastreabilidade (modo local)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

FONTE = os.environ.get("FORZY_FONTE", "api").strip().lower()
API = os.environ.get("FORZY_API", "http://localhost:8000")

SENSORES = ["tensao_V", "corrente_A", "temperatura_C", "rotacao_RPM", "vibracao_mm_s",
            "pressao_bar", "eficiencia_pct", "thd_tensao_pct", "corrente_partida_A"]

_COLUNAS_REFERENCIA = ["timestamp", "regime", "label_anomalia", "classe_manutencao"]


# ===========================================================================
# Modo API (HTTP)
# ===========================================================================
def _http_saude():
    import requests
    try:
        return requests.get(f"{API}/saude", timeout=10).json()
    except Exception as exc:
        return {"status": "erro", "detalhe": str(exc)}


def _http_manifesto():
    import requests
    try:
        return requests.get(f"{API}/modelos", timeout=10).json()
    except Exception:
        return {}


def _http_leituras(inicio, n):
    import requests
    r = requests.get(f"{API}/v1/simulacao/leituras",
                     params={"inicio": inicio, "n": n}, timeout=30)
    r.raise_for_status()
    return r.json()


def _http_predizer(leituras, motor_id, modo):
    import requests
    r = requests.post(f"{API}/v1/predicao",
                      json={"motor_id": motor_id, "modo": modo, "leituras": leituras},
                      timeout=120)
    r.raise_for_status()
    return r.json()


def _http_historico(motor_id, limite):
    import requests
    try:
        return requests.get(f"{API}/v1/historico",
                            params={"motor_id": motor_id, "limite": limite},
                            timeout=30).json()["registros"]
    except Exception:
        return []


# ===========================================================================
# Modo local (motor de inferência no próprio processo)
# ===========================================================================
_RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _localizar(candidatos):
    for c in candidatos:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    return None


def _dir_modelos():
    return _localizar([os.environ.get("FORZY_MODELOS"),
                       os.path.join(_RAIZ, "sprint3", "modelos"),
                       os.path.join(_RAIZ, "modelos"),
                       os.path.join(os.getcwd(), "modelos")])


def _csv_simulacao():
    return _localizar([os.environ.get("FORZY_DADOS"),
                       os.path.join(_RAIZ, "sprint2", "data", "forzy_motor_sprint2.csv"),
                       os.path.join(_RAIZ, "dados", "forzy_motor_sprint2.csv"),
                       os.path.join(os.getcwd(), "dados", "forzy_motor_sprint2.csv")])


_motor_local = None
_df_sim = None


def _motor():
    """Instancia (uma única vez) o motor de inferência híbrido."""
    global _motor_local
    if _motor_local is None:
        if _RAIZ not in sys.path:
            sys.path.insert(0, _RAIZ)
        try:
            from sprint3.api.servico_inferencia import MotorInferenciaHibrido
        except Exception:
            from motor.servico_inferencia import MotorInferenciaHibrido
        banco = os.environ.get("FORZY_BANCO") or os.path.join(
            os.environ.get("TMPDIR", "/tmp"), "forzy_inferencias.db")
        _motor_local = MotorInferenciaHibrido(dir_modelos=_dir_modelos(), banco=banco)
    return _motor_local


def _serie():
    global _df_sim
    if _df_sim is None:
        caminho = _csv_simulacao()
        if caminho is None:
            raise FileNotFoundError("dataset de simulação não encontrado")
        _df_sim = pd.read_csv(caminho, usecols=_COLUNAS_REFERENCIA + SENSORES)
    return _df_sim


def _local_saude():
    try:
        m = _motor()
        return {"status": "ok", "modelos_carregados": sorted(m.modelos.keys()),
                "vqc_disponivel": m._vqc is not None,
                "versao_modelos": m.manifesto.get("versao_modelos"),
                "execucao": "em processo (sem camada HTTP)"}
    except Exception as exc:
        return {"status": "erro", "detalhe": str(exc)}


def _local_manifesto():
    try:
        return _motor().manifesto
    except Exception:
        return {}


def _local_leituras(inicio, n):
    df = _serie()
    fim = min(inicio + n, len(df))
    bloco = df.iloc[inicio:fim]
    return {"inicio": inicio, "n": len(bloco), "total": len(df),
            "leituras": bloco[SENSORES].to_dict(orient="records"),
            "referencia": bloco[_COLUNAS_REFERENCIA].to_dict(orient="records")}


def _local_predizer(leituras, motor_id, modo):
    X = np.array([[float(l[s]) for s in SENSORES] for l in leituras], dtype=float)
    return _motor().diagnosticar(X, motor_id=motor_id, modo=modo)


def _local_historico(motor_id, limite):
    try:
        return _motor().historico(motor_id=motor_id, limite=limite)
    except Exception:
        return []


# ===========================================================================
# Interface pública (idêntica nos dois modos)
# ===========================================================================
_LOCAL = FONTE == "local"

saude = _local_saude if _LOCAL else _http_saude
manifesto = _local_manifesto if _LOCAL else _http_manifesto


def buscar_leituras(inicio, n):
    return _local_leituras(inicio, n) if _LOCAL else _http_leituras(inicio, n)


def predizer(leituras, motor_id, modo):
    return _local_predizer(leituras, motor_id, modo) if _LOCAL \
        else _http_predizer(leituras, motor_id, modo)


def historico(motor_id, limite=60):
    return _local_historico(motor_id, limite) if _LOCAL else _http_historico(motor_id, limite)


def descricao_origem():
    """Texto curto identificando de onde vêm os diagnósticos exibidos."""
    return ("motor de inferência em processo (sem camada HTTP)" if _LOCAL
            else f"API REST em {API}")
