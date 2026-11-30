# -*- coding: utf-8 -*-
"""
FORZY / Digital Twin - Sprint 1
Gerador do dataset sintetico de um motor industrial trifasico 220 V (7,5 kW).

Frequencia de amostragem: 1 leitura por minuto.
Sementes fixadas (random_state=42) para reprodutibilidade.

Saidas:
  data/forzy_motor_sprint1.csv
  data/dicionario_dados_sprint1.csv
  data/dicionario_dados_sprint1.md
"""
import os
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Definicao dos regimes de operacao (linha do tempo de 1.500 minutos)
# ---------------------------------------------------------------------------
# tipo: normal | degradacao | sobrecarga | superaquecimento | parada
SEGMENTOS = [
    ("normal",            0,   260),
    ("degradacao",      260,   430),   # degradacao gradual ate falha iminente
    ("parada",          430,   445),   # parada programada / intervencao
    ("normal",          445,   580),
    ("sobrecarga",      580,   645),   # anomalia operacional 1
    ("normal",          645,   805),
    ("superaquecimento",805,   880),   # anomalia operacional 2
    ("normal",          880,  1010),
    ("degradacao",     1010,  1195),   # segunda janela de degradacao
    ("parada",         1195,  1208),
    ("normal",         1208,  1320),
    ("sobrecarga",     1320,  1378),   # anomalia operacional 3
    ("normal",         1378,  1500),
]
N = SEGMENTOS[-1][2]

tipo = np.empty(N, dtype=object)
# severidade continua da degradacao mecanica (0 = saudavel, 1 = falha iminente)
degradacao = np.zeros(N)
# fator de carga do motor (p.u. da carga nominal)
carga = np.zeros(N)
# falha de refrigeracao (0/1) usada no cenario de superaquecimento
falha_refrig = np.zeros(N)

carga_base = 0.78
# amplitude do degrau de sobrecarga por evento: o 1o evento e moderado (alerta)
# e o 2o e severo (critico), para cobrir as duas classes de urgencia.
AMPL_SOBRECARGA = np.zeros(N)
AMPL_SOBRECARGA[580:645] = 0.36
AMPL_SOBRECARGA[1320:1378] = 0.58

for nome, ini, fim in SEGMENTOS:
    n = fim - ini
    t = np.linspace(0, 1, n)
    tipo[ini:fim] = nome
    if nome == "normal":
        carga[ini:fim] = carga_base + 0.06 * np.sin(2 * np.pi * t * rng.uniform(0.6, 1.4)) \
                         + rng.normal(0, 0.02, n)
        degradacao[ini:fim] = rng.normal(0.04, 0.012, n).clip(0, None)
    elif nome == "degradacao":
        # rampa nao linear: desgaste acelera no final da janela
        degradacao[ini:fim] = (0.05 + 0.95 * t ** 1.3) + rng.normal(0, 0.018, n)
        carga[ini:fim] = carga_base + 0.05 * np.sin(2 * np.pi * t * 1.1) + rng.normal(0, 0.02, n)
    elif nome == "sobrecarga":
        # degrau de carga com rampa de entrada e saida
        perfil = np.minimum(1.0, np.minimum(t / 0.15, (1 - t) / 0.15 + 1))
        carga[ini:fim] = carga_base + AMPL_SOBRECARGA[ini] * perfil + rng.normal(0, 0.025, n)
        degradacao[ini:fim] = rng.normal(0.08, 0.02, n).clip(0, None)
    elif nome == "superaquecimento":
        perfil = np.minimum(1.0, t / 0.2)
        falha_refrig[ini:fim] = perfil
        carga[ini:fim] = carga_base + 0.10 * perfil + rng.normal(0, 0.02, n)
        degradacao[ini:fim] = rng.normal(0.10, 0.025, n).clip(0, None)
    elif nome == "parada":
        carga[ini:fim] = np.linspace(carga_base * 0.9, 0.02, n).clip(0, None)
        degradacao[ini:fim] = 0.02

degradacao = np.clip(degradacao, 0, 1.15)
carga = np.clip(carga, 0.0, 1.45)

# ---------------------------------------------------------------------------
# 2. Modelo fisico simplificado dos sensores
# ---------------------------------------------------------------------------
parado = carga < 0.10

# --- Tensao de alimentacao (V) -------------------------------------------
# rede 220 V com flutuacao lenta + queda proporcional a corrente demandada
flut_rede = 1.8 * np.sin(2 * np.pi * np.arange(N) / 720.0 + 0.7)
tensao = 220.0 + flut_rede - 5.0 * (carga - carga_base) + rng.normal(0, 1.1, N)

# --- Corrente de linha (A) -----------------------------------------------
# I ~= I_vazio + k*carga, com acrescimo por atrito/desgaste (degradacao)
corrente = 3.2 + 19.5 * carga + 2.6 * degradacao + rng.normal(0, 0.32, N)
corrente = np.where(parado, rng.normal(0.35, 0.08, N).clip(0, None), corrente)

# --- Rotacao (RPM) --------------------------------------------------------
# motor 4 polos / 60 Hz -> 1800 RPM sincrono; escorregamento cresce com carga
rotacao = 1800.0 - 42.0 * carga - 26.0 * degradacao \
          + 0.35 * (tensao - 220.0) + rng.normal(0, 3.6, N)
rotacao = np.where(parado, rng.normal(0, 6, N).clip(0, None), rotacao)

# --- Temperatura da carcaca (C) ------------------------------------------
# alvo termico + inercia (filtro exponencial de 1a ordem, tau ~ 12 min)
amb = 27.0 + 2.0 * np.sin(2 * np.pi * np.arange(N) / 1440.0)
alvo = amb + 45.0 * carga ** 1.35 + 28.0 * degradacao ** 1.25 + 22.0 * falha_refrig
temperatura = np.zeros(N)
temperatura[0] = alvo[0]
alpha = 1 - np.exp(-1 / 12.0)
for i in range(1, N):
    temperatura[i] = temperatura[i - 1] + alpha * (alvo[i] - temperatura[i - 1])
temperatura += rng.normal(0, 0.75, N)

# --- Vibracao RMS (mm/s) --------------------------------------------------
# ISO 10816: <2,8 bom | 2,8-4,5 aceitavel | 4,5-7,1 alerta | >7,1 inaceitavel
vibracao = 0.9 + 1.05 * carga + 5.6 * degradacao ** 1.55 \
           + 0.9 * falha_refrig * rng.random(N) + rng.normal(0, 0.16, N)
vibracao = np.where(parado, rng.normal(0.12, 0.04, N).clip(0.01, None), vibracao)

# ---------------------------------------------------------------------------
# 3. Rotulagem dos dois cenarios
# ---------------------------------------------------------------------------
# Indice de condicao usado apenas para gerar rotulos coerentes (nao e feature)
sobrecarga_rel = np.clip((carga - 0.98) / 0.32, 0, 1)
termico_rel = np.clip((temperatura - 75.0) / 15.0, 0, 1)
mecanico_rel = np.clip(degradacao / 0.95, 0, 1)
indice_condicao = np.maximum.reduce([sobrecarga_rel, termico_rel, mecanico_rel])
indice_condicao = np.where(parado, 0.0, indice_condicao)

# Cenario 1 - deteccao de anomalia (binario)
label_anomalia = (indice_condicao > 0.34).astype(int)

# Cenario 2 - urgencia de manutencao (multiclasse)
classe_manutencao = np.where(indice_condicao > 0.68, "critico",
                      np.where(indice_condicao > 0.34, "alerta", "normal"))

timestamps = pd.date_range("2026-03-02 06:00:00", periods=N, freq="1min")

df = pd.DataFrame({
    "timestamp": timestamps,
    "tensao_V": np.round(tensao, 2),
    "corrente_A": np.round(corrente, 3),
    "temperatura_C": np.round(temperatura, 2),
    "rotacao_RPM": np.round(rotacao, 1),
    "vibracao_mm_s": np.round(vibracao, 3),
    "regime": tipo,
    "label_anomalia": label_anomalia,
    "classe_manutencao": classe_manutencao,
})

csv_path = os.path.join(DATA, "forzy_motor_sprint1.csv")
df.to_csv(csv_path, index=False)

# ---------------------------------------------------------------------------
# 4. Dicionario de dados
# ---------------------------------------------------------------------------
dic = pd.DataFrame([
    ["timestamp", "data/hora (ISO 8601)", "-", "2026-03-02 06:00 a 2026-03-03 06:59",
     "Instante da leitura; amostragem de 1 leitura por minuto."],
    ["tensao_V", "float", "V", "212 - 228",
     "Tensão eficaz de alimentação da linha (nominal 220 V). Cai levemente sob aumento de carga."],
    ["corrente_A", "float", "A", "0,2 - 33",
     "Corrente eficaz de linha. Proporcional ao fator de carga; cresce com o atrito por desgaste."],
    ["temperatura_C", "float", "°C", "28 - 100",
     "Temperatura da carcaça medida por PT100. Possui inércia térmica (tau ≈ 12 min)."],
    ["rotacao_RPM", "float", "RPM", "0 - 1800",
     "Rotação do eixo (motor de 4 polos, 60 Hz, síncrono 1.800 RPM). Cai com carga e desgaste."],
    ["vibracao_mm_s", "float", "mm/s", "0,03 - 9,5",
     "Velocidade de vibração RMS conforme ISO 10816 (< 2,8 boa; 4,5-7,1 alerta; > 7,1 inaceitável). Valores abaixo de 0,2 correspondem a paradas."],
    ["regime", "categórico", "-", "normal | degradacao | sobrecarga | superaquecimento | parada",
     "Regime gerador do registro. Metadado de rastreabilidade — não é usado como variável de entrada."],
    ["label_anomalia", "int", "-", "0 | 1",
     "Cenário 1: 0 = operação normal; 1 = anomalia (sobrecarga, superaquecimento ou desgaste severo)."],
    ["classe_manutencao", "categórico", "-", "normal | alerta | critico",
     "Cenário 2: urgência de intervenção de manutenção."],
], columns=["variavel", "tipo", "unidade", "faixa_esperada", "descricao"])
dic.to_csv(os.path.join(DATA, "dicionario_dados_sprint1.csv"), index=False)

with open(os.path.join(DATA, "dicionario_dados_sprint1.md"), "w", encoding="utf-8") as f:
    f.write("# Dicionário de dados - Sprint 1 (FORZY)\n\n")
    f.write("| Variável | Tipo | Unidade | Faixa esperada | Descrição |\n")
    f.write("|---|---|---|---|---|\n")
    for _, r in dic.iterrows():
        f.write(f"| `{r.variavel}` | {r.tipo} | {r.unidade} | {r.faixa_esperada} | {r.descricao} |\n")

# ---------------------------------------------------------------------------
# 5. Resumo
# ---------------------------------------------------------------------------
print(f"Registros: {len(df)}")
print(f"Periodo  : {df.timestamp.min()}  ->  {df.timestamp.max()}")
print("\nRegimes:\n", df.regime.value_counts().to_string())
print("\nCenario 1 (label_anomalia):\n", df.label_anomalia.value_counts().to_string())
print("\nCenario 2 (classe_manutencao):\n", df.classe_manutencao.value_counts().to_string())
print("\nEstatisticas descritivas:\n",
      df[["tensao_V","corrente_A","temperatura_C","rotacao_RPM","vibracao_mm_s"]].describe().round(2).to_string())
print(f"\nArquivo salvo em: {csv_path}")
