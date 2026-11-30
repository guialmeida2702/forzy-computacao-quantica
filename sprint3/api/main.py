# -*- coding: utf-8 -*-
"""
FORZY / Sprint 3 - API de predicao do Digital Twin.

Executar:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
Documentacao interativa (OpenAPI):  http://localhost:8000/docs
"""
from __future__ import annotations
import os, json
from typing import List, Optional, Literal

import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .servico_inferencia import MotorInferenciaHibrido
from .features import SENSORES

DIR_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_motor_ref = {}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Carrega os modelos e aquece os caches de kernel antes de aceitar trafego.

    O aquecimento e feito na partida (e nao na primeira requisicao) para que a
    latencia observada pelo cliente seja a de regime permanente.
    """
    _motor_ref["motor"] = MotorInferenciaHibrido()
    yield
    _motor_ref.clear()


app = FastAPI(
    lifespan=ciclo_de_vida,
    title="FORZY Digital Twin - API de Predicao Hibrida (Classico + QML)",
    version="1.0.0",
    description=(
        "Servico de inferencia do gemeo digital de motores industriais 220 V da FORZY.\n\n"
        "Recebe leituras de sensores e devolve (i) deteccao de anomalia e (ii) risco de "
        "falha / urgencia de manutencao, indicando o nivel de confianca e qual modelo "
        "(classico ou quantico) produziu cada resultado.\n\n"
        "Os modelos quanticos (QSVC com ZZFeatureMap de 4 qubits e VQC com ansatz "
        "RealAmplitudes) sao os validados nos Sprints 1 e 2 e executam no simulador "
        "statevector do Qiskit."
    ),
)

def motor() -> MotorInferenciaHibrido:
    if "motor" not in _motor_ref:
        _motor_ref["motor"] = MotorInferenciaHibrido()
    return _motor_ref["motor"]


# ----------------------------------------------------------------- esquemas
class Leitura(BaseModel):
    """Uma leitura instantanea dos sensores do motor."""
    tensao_V: float = Field(..., description="Tensao eficaz de alimentacao (V)", examples=[220.4])
    corrente_A: float = Field(..., description="Corrente eficaz de linha (A)", examples=[18.9])
    temperatura_C: float = Field(..., description="Temperatura da carcaca (C)", examples=[62.1])
    rotacao_RPM: float = Field(..., description="Rotacao do eixo (RPM)", examples=[1764.0])
    vibracao_mm_s: Optional[float] = Field(1.85, description="Vibracao RMS ISO 10816 (mm/s)")
    pressao_bar: Optional[float] = Field(6.12, description="Pressao do circuito de lubrificacao (bar)")
    eficiencia_pct: Optional[float] = Field(90.9, description="Eficiencia energetica (%)")
    thd_tensao_pct: Optional[float] = Field(2.2, description="Distorcao harmonica total de tensao (%)")
    corrente_partida_A: Optional[float] = Field(126.0, description="Pico de corrente de partida do ciclo (A)")

    def vetor(self) -> List[float]:
        return [getattr(self, s) for s in SENSORES]


class PedidoPredicao(BaseModel):
    motor_id: str = Field("MOTOR-220V-01", description="Identificador do ativo no Digital Twin")
    modo: Literal["auto", "classico", "quantico", "vqc"] = Field(
        "auto", description="Motor de inferencia: classico, quantico (QSVC), vqc ou auto")
    leituras: List[Leitura] = Field(..., min_length=1,
        description="Serie de leituras em ordem cronologica. O modelo usa as 15 mais recentes; "
                    "se houver menos, a leitura mais antiga e replicada (padding causal).")

    model_config = {"json_schema_extra": {"examples": [{
        "motor_id": "MOTOR-220V-01", "modo": "quantico",
        "leituras": [
            {"tensao_V": 219.8, "corrente_A": 24.1, "temperatura_C": 88.4,
             "rotacao_RPM": 1742.0, "vibracao_mm_s": 4.9, "pressao_bar": 5.2,
             "eficiencia_pct": 82.3, "thd_tensao_pct": 4.1, "corrente_partida_A": 141.0}
        ]}]}}


class PedidoLote(BaseModel):
    motor_id: str = "MOTOR-220V-01"
    modo: Literal["auto", "classico", "quantico", "vqc"] = "auto"
    janelas: List[List[Leitura]]


# ------------------------------------------------------------------ rotas
@app.get("/", tags=["meta"], summary="Identificacao do servico")
def raiz():
    return {"servico": "FORZY Digital Twin - API de predicao hibrida",
            "versao": app.version, "documentacao": "/docs",
            "cenarios": ["deteccao de anomalias", "predicao de manutencao"]}


@app.get("/saude", tags=["meta"], summary="Health check")
def saude():
    try:
        m = motor()
        return {"status": "ok", "modelos_carregados": sorted(m.modelos.keys()),
                "vqc_disponivel": m._vqc is not None,
                "versao_modelos": m.manifesto.get("versao_modelos")}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"servico indisponivel: {exc}")


@app.get("/modelos", tags=["meta"], summary="Manifesto dos modelos em producao")
def modelos():
    return motor().manifesto


@app.post("/v1/predicao", tags=["inferencia"],
          summary="Diagnostico de um ativo a partir de leituras de sensores")
def predicao(pedido: PedidoPredicao):
    leituras = np.array([l.vetor() for l in pedido.leituras], dtype=float)
    try:
        return motor().diagnosticar(leituras, motor_id=pedido.motor_id, modo=pedido.modo)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/v1/predicao/lote", tags=["inferencia"], summary="Diagnostico em lote")
def predicao_lote(pedido: PedidoLote):
    saidas = []
    for janela in pedido.janelas:
        leituras = np.array([l.vetor() for l in janela], dtype=float)
        saidas.append(motor().diagnosticar(leituras, motor_id=pedido.motor_id, modo=pedido.modo))
    return {"n": len(saidas), "resultados": saidas}


@app.get("/v1/historico", tags=["inferencia"],
         summary="Historico persistido de inferencias (rastreabilidade)")
def historico(motor_id: Optional[str] = None, limite: int = Query(200, ge=1, le=5000)):
    return {"registros": motor().historico(motor_id, limite)}


@app.get("/v1/simulacao/leituras", tags=["simulacao"],
         summary="Serie de leituras reais do dataset (alimenta o dashboard)")
def simulacao(inicio: int = Query(0, ge=0), n: int = Query(15, ge=1, le=240)):
    import pandas as pd
    caminho = os.path.abspath(os.path.join(DIR_BASE, "..", "sprint2", "data",
                                           "forzy_motor_sprint2.csv"))
    if not os.path.exists(caminho):
        raise HTTPException(status_code=404, detail="dataset de simulacao nao encontrado")
    df = pd.read_csv(caminho, usecols=["timestamp", "regime", "label_anomalia",
                                       "classe_manutencao"] + SENSORES)
    fim = min(inicio + n, len(df))
    bloco = df.iloc[inicio:fim]
    return {"inicio": inicio, "n": len(bloco), "total": len(df),
            "leituras": bloco[SENSORES].to_dict(orient="records"),
            "referencia": bloco[["timestamp", "regime", "label_anomalia",
                                 "classe_manutencao"]].to_dict(orient="records")}
