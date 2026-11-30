# FORZY Digital Twin — Sprint 3
## Integração do QML ao gêmeo digital: pipeline híbrido, API e dashboard

Produto funcional de ponta a ponta: da leitura dos sensores à inferência híbrida
(clássica/quântica) e à visualização em dashboard.

---

## 1. Estrutura

```
sprint3/
├── api/
│   ├── features.py             extração clássica de características (idêntica ao treino)
│   ├── servico_inferencia.py   motor de inferência híbrida + persistência SQLite
│   └── main.py                 API REST (FastAPI)
├── dashboard/
│   ├── app.py                  dashboard do Digital Twin (Streamlit)
│   └── fonte_dados.py          camada de acesso: API REST (HTTP) ou motor em processo
├── modelos/                    artefatos exportados pelo Sprint 2 + manifesto versionado
├── src/
│   ├── 01_diagrama_arquitetura.py
│   ├── 02_avaliacao_integrada.py    latência, vazão e qualidade fim a fim
│   ├── 03_teste_api.py              teste funcional e coleta de exemplos
│   └── 04_capturas_dashboard.py     capturas automatizadas (Playwright)
├── data/inferencias.db         histórico de inferências (rastreabilidade)
├── figures/                    diagrama, gráficos de avaliação e capturas
└── results/                    métricas e exemplos de requisição/resposta
```

## 2. Como executar

```bash
pip install qiskit qiskit-machine-learning scikit-learn imbalanced-learn \
            fastapi uvicorn streamlit plotly requests

# terminal 1 — API (carrega os modelos e aquece os caches na partida)
cd sprint3 && uvicorn api.main:app --host 0.0.0.0 --port 8000

# terminal 2 — dashboard
cd sprint3 && FORZY_API=http://localhost:8000 streamlit run dashboard/app.py

# alternativa: processo único, sem API (o painel instancia o motor de inferência)
cd sprint3 && FORZY_FONTE=local streamlit run dashboard/app.py
```

Documentação interativa (OpenAPI/Swagger): <http://localhost:8000/docs>

## 3. Contrato da API

| Método | Rota | Finalidade |
|---|---|---|
| `GET`  | `/` | Identificação do serviço |
| `GET`  | `/saude` | Health check: modelos carregados e versão |
| `GET`  | `/modelos` | Manifesto dos modelos em produção |
| `POST` | `/v1/predicao` | Diagnóstico de um ativo a partir de leituras |
| `POST` | `/v1/predicao/lote` | Diagnóstico em lote |
| `GET`  | `/v1/historico` | Histórico persistido (rastreabilidade) |
| `GET`  | `/v1/simulacao/leituras` | Série real de sensores (alimenta o dashboard) |

### 3.1 Requisição — `POST /v1/predicao`

```json
{
  "motor_id": "MOTOR-220V-01",
  "modo": "quantico",
  "leituras": [
    {
      "tensao_V": 219.56, "corrente_A": 19.117, "temperatura_C": 65.68,
      "rotacao_RPM": 1761.5, "vibracao_mm_s": 2.205, "pressao_bar": 5.891,
      "eficiencia_pct": 90.35, "thd_tensao_pct": 2.489, "corrente_partida_A": 148.6
    }
  ]
}
```

* `modo`: `classico` | `quantico` | `vqc` | `auto`.
* `leituras`: série em ordem cronológica. O modelo usa as **15 leituras mais
  recentes**; com menos, a leitura mais antiga é replicada (padding causal).
* Obrigatórios: `tensao_V`, `corrente_A`, `temperatura_C`, `rotacao_RPM`.
  Os demais canais têm valores nominais como padrão.

### 3.2 Resposta

```json
{
  "id_inferencia": "90462d63-2a57-4219-8719-08e16cb2c9e9",
  "momento": "2026-08-28T20:33:47",
  "motor_id": "MOTOR-220V-01",
  "modo_solicitado": "quantico",
  "deteccao_anomalia": {
    "classe": "anomalia", "codigo": 1,
    "probabilidade_anomalia": 1.0, "confianca": 1.0,
    "modelo": "QSVC híbrido (quântico · simulador Qiskit)"
  },
  "predicao_manutencao": {
    "classe": "critico",
    "probabilidades": {"alerta": 0.0, "critico": 1.0, "normal": 0.0},
    "confianca": 1.0, "risco_falha_pct": 100.0,
    "modelo": "QSVC híbrido (quântico · simulador Qiskit)"
  },
  "recomendacao": "Parar o ativo na próxima janela de produção e executar manutenção corretiva programada. Acionar ordem de serviço prioritária.",
  "latencia_ms": {"total": 67.4, "extracao_features": 1.495, "cenario1": 26.9, "cenario2": 38.93},
  "versao_modelos": "1.0.0",
  "n_leituras_recebidas": 15,
  "aviso": null
}
```

`risco_falha_pct = 100 · (0,5 · P(alerta) + 1,0 · P(crítico))`.

### 3.3 Exemplo com `curl`

```bash
curl -X POST http://localhost:8000/v1/predicao \
  -H "Content-Type: application/json" \
  -d '{"motor_id":"MOTOR-220V-01","modo":"quantico","leituras":[
       {"tensao_V":219.8,"corrente_A":24.1,"temperatura_C":88.4,"rotacao_RPM":1742.0,
        "vibracao_mm_s":4.9,"pressao_bar":5.2,"eficiencia_pct":82.3,
        "thd_tensao_pct":4.1,"corrente_partida_A":141.0}]}'
```

### 3.4 Erros

| Código | Situação |
|---|---|
| `422` | Corpo inválido (ex.: `leituras` vazio, campo obrigatório ausente) |
| `500` | Falha na inferência (o serviço já tenta a queda para o modelo clássico antes) |
| `503` | Serviço indisponível (modelos não carregados) |

## 4. Modos de execução

| Modo | Cenário 1 (anomalia) | Cenário 2 (manutenção) | Latência média |
|---|---|---|---|
| `classico` | Random Forest | Random Forest | ~45 ms |
| `quantico` | QSVC híbrido (4 qubits) | QSVC híbrido (4 qubits) | ~68 ms |
| `vqc` | QSVC híbrido | VQC RealAmplitudes | ~38 ms |
| `auto` | quântico com queda automática para o clássico e orçamento de 2.000 ms | | — |

## 5. Nota de desempenho

O `FidelityStatevectorKernel` limpa o cache de statevectors a cada chamada de
`evaluate()`. Sem ajuste, cada inferência reconstrói e simula um circuito por
vetor de suporte — 270 no Cenário 1 e 976 no Cenário 2, isto é, **1.246 circuitos
por diagnóstico completo** —, custando cerca de **12 s por predição**. O serviço
desliga a limpeza automática (`_auto_clear_cache = False`) e aquece os caches na
partida, o que reduz a latência para **cerca de 68 ms** — ganho de aproximadamente
**180×**.

Ajuste equivalente foi aplicado ao ramo clássico: os modelos Random Forest foram
treinados com `n_jobs=-1`, e o custo de orquestração do *joblib* domina a latência
em predição unitária. Fixar `n_jobs=1` na carga reduziu o modo clássico de cerca
de 140 ms para menos de 50 ms.

---

## Publicação

O painel está publicado em **https://forzy-digital-twin.streamlit.app**, a partir do
repositório **https://github.com/guialmeida2702/forzy-digital-twin**.

A plataforma executa um único processo (apenas o aplicativo Streamlit), portanto não há
um segundo processo servindo a API REST: o ponto de entrada `streamlit_app.py` do
repositório de publicação seleciona o modo `FORZY_FONTE=local`, no qual o painel
instancia o próprio `MotorInferenciaHibrido`. Muda apenas a camada de transporte — os
artefatos `.pkl`, o módulo `forzy_qml.features` e a lógica de decisão são os mesmos.

A primeira carga leva de 20 a 40 s: o serviço pré-computa e mantém em cache os
statevectors dos vetores de suporte do kernel quântico.
