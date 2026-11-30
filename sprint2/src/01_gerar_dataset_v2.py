# -*- coding: utf-8 -*-
"""
FORZY / Digital Twin - Sprint 2
Refinamento do dataset sintetico do Sprint 1.

Evolucoes em relacao ao Sprint 1:
  (a) 6.000 registros (1 leitura/min) cobrindo 8 ciclos de producao com
      paradas programadas e transitorios de partida;
  (b) 4 variaveis adicionais: pressao (bar), eficiencia energetica (%),
      THD de tensao (%) e corrente de partida (A);
  (c) anomalias multivariadas (superaquecimento + desbalanceamento de carga);
  (d) ruido gaussiano com SNR controlado entre 10 e 30 dB em temperatura,
      corrente e vibracao;
  (e) amostras adversariais - anomalias mascaradas por ruido, com assinatura
      atenuada ate se assemelhar a operacao normal;
  (f) drift temporal de calibracao dos sensores de vibracao e temperatura.

O rotulo e sempre derivado da condicao FISICA verdadeira (antes de ruido,
mascaramento e drift), o que torna as amostras adversariais genuinamente
dificeis - exatamente o efeito desejado para o teste de robustez.
"""
import os
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data"); os.makedirs(DATA, exist_ok=True)

N = 6000                      # 6.000 minutos ~ 4,17 dias de operacao
CARGA_BASE = 0.78

# ---------------------------------------------------------------------------
# 1. Linha do tempo: 8 ciclos de producao com parada programada entre eles
# ---------------------------------------------------------------------------
# Cada ciclo: partida (3 min) -> operacao (script de regimes) -> parada (25-45 min)
ciclos = [
    # (regimes de operacao do ciclo, duracao total de operacao)
    [("normal", 470)],
    [("normal", 180), ("degradacao", 300), ("normal", 40)],
    [("normal", 250), ("sobrecarga", 90), ("normal", 200)],
    [("normal", 200), ("superaquecimento", 110), ("normal", 230)],
    [("normal", 150), ("multivariada", 130), ("normal", 260)],
    [("normal", 210), ("degradacao", 350), ("normal", 60)],
    [("normal", 300), ("sobrecarga", 70), ("superaquecimento", 90), ("normal", 150)],
    [("normal", 240), ("multivariada", 120), ("degradacao", 280), ("normal", 120)],
]

regime = np.empty(N, dtype=object); regime[:] = "normal"
degradacao = np.zeros(N)
carga = np.full(N, CARGA_BASE)
falha_refrig = np.zeros(N)
desbalanceamento = np.zeros(N)      # desbalanceamento de carga entre fases (0-1)
ciclo_id = np.zeros(N, dtype=int)
minutos_desde_partida = np.zeros(N)

i = 0; c = 0
while i < N and c < len(ciclos):
    c += 1
    # --- transitorio de partida (3 min) ---
    dur = min(3, N - i)
    regime[i:i+dur] = "partida"
    carga[i:i+dur] = np.linspace(0.05, CARGA_BASE, dur)
    ciclo_id[i:i+dur] = c
    minutos_desde_partida[i:i+dur] = np.arange(dur)
    inicio_ciclo = i
    i += dur
    # --- operacao ---
    for nome, dur in ciclos[c-1]:
        dur = min(dur, N - i)
        if dur <= 0: break
        t = np.linspace(0, 1, max(dur, 2))[:dur]
        regime[i:i+dur] = nome
        ciclo_id[i:i+dur] = c
        minutos_desde_partida[i:i+dur] = np.arange(i-inicio_ciclo, i-inicio_ciclo+dur)
        if nome == "normal":
            carga[i:i+dur] = CARGA_BASE + 0.06*np.sin(2*np.pi*t*rng.uniform(0.6, 1.6)) + rng.normal(0, 0.02, dur)
            degradacao[i:i+dur] = rng.normal(0.04, 0.012, dur).clip(0, None)
        elif nome == "degradacao":
            degradacao[i:i+dur] = (0.05 + 0.95*t**1.3) + rng.normal(0, 0.018, dur)
            carga[i:i+dur] = CARGA_BASE + 0.05*np.sin(2*np.pi*t*1.1) + rng.normal(0, 0.02, dur)
        elif nome == "sobrecarga":
            perf = np.minimum(1.0, np.minimum(t/0.15, (1-t)/0.15 + 1))
            amp = rng.uniform(0.34, 0.60)
            carga[i:i+dur] = CARGA_BASE + amp*perf + rng.normal(0, 0.025, dur)
            degradacao[i:i+dur] = rng.normal(0.08, 0.02, dur).clip(0, None)
        elif nome == "superaquecimento":
            perf = np.minimum(1.0, t/0.2)
            falha_refrig[i:i+dur] = perf
            carga[i:i+dur] = CARGA_BASE + 0.10*perf + rng.normal(0, 0.02, dur)
            degradacao[i:i+dur] = rng.normal(0.10, 0.025, dur).clip(0, None)
        elif nome == "multivariada":
            # anomalia multivariada: falha de refrigeracao + desbalanceamento de carga
            perf = np.minimum(1.0, t/0.25)
            falha_refrig[i:i+dur] = 0.75*perf
            desbalanceamento[i:i+dur] = 0.85*perf + rng.normal(0, 0.03, dur)
            carga[i:i+dur] = CARGA_BASE + 0.16*perf + rng.normal(0, 0.025, dur)
            degradacao[i:i+dur] = (0.10 + 0.35*t) + rng.normal(0, 0.02, dur)
        i += dur
    # --- parada programada ---
    dur = min(int(rng.integers(25, 46)), N - i)
    if dur > 0:
        regime[i:i+dur] = "parada_programada"
        carga[i:i+dur] = np.linspace(CARGA_BASE*0.8, 0.0, dur).clip(0, None)
        degradacao[i:i+dur] = 0.02
        ciclo_id[i:i+dur] = c
        i += dur
if i < N:   # completa o ultimo trecho com operacao normal
    regime[i:N] = "normal"; ciclo_id[i:N] = c
    carga[i:N] = CARGA_BASE + rng.normal(0, 0.02, N-i)
    degradacao[i:N] = rng.normal(0.04, 0.012, N-i).clip(0, None)

degradacao = np.clip(degradacao, 0, 1.15)
carga = np.clip(carga, 0.0, 1.50)
desbalanceamento = np.clip(desbalanceamento, 0, 1.0)
parado = carga < 0.10

# ---------------------------------------------------------------------------
# 2. Sinais fisicos "limpos" (ground truth, antes de ruido/drift/mascaramento)
# ---------------------------------------------------------------------------
amb = 27.0 + 2.0*np.sin(2*np.pi*np.arange(N)/1440.0)
flut = 1.8*np.sin(2*np.pi*np.arange(N)/720.0 + 0.7)

tensao = 220.0 + flut - 5.0*(carga - CARGA_BASE) - 2.5*desbalanceamento + rng.normal(0, 1.1, N)
corrente = 3.2 + 19.5*carga + 2.6*degradacao + 2.2*desbalanceamento + rng.normal(0, 0.32, N)
corrente = np.where(parado, rng.normal(0.35, 0.08, N).clip(0, None), corrente)

rotacao = 1800.0 - 42.0*carga - 26.0*degradacao - 12.0*desbalanceamento \
          + 0.35*(tensao - 220.0) + rng.normal(0, 3.6, N)
rotacao = np.where(parado, rng.normal(0, 6, N).clip(0, None), rotacao)

alvo = amb + 45.0*carga**1.35 + 28.0*degradacao**1.25 + 22.0*falha_refrig + 9.0*desbalanceamento
temperatura = np.zeros(N); temperatura[0] = alvo[0]
alpha = 1 - np.exp(-1/12.0)
for k in range(1, N):
    temperatura[k] = temperatura[k-1] + alpha*(alvo[k] - temperatura[k-1])
temperatura += rng.normal(0, 0.75, N)

vibracao = 0.9 + 1.05*carga + 5.6*degradacao**1.55 + 3.2*desbalanceamento**1.2 \
           + 0.5*falha_refrig + rng.normal(0, 0.16, N)
vibracao = np.where(parado, rng.normal(0.12, 0.04, N).clip(0.01, None), vibracao)

# --- variaveis novas do Sprint 2 -------------------------------------------
# Pressao do circuito de lubrificacao/refrigeracao (bar): cai com desgaste e
# com falha de refrigeracao (perda de carga / vazamento).
pressao = 6.20 - 1.35*degradacao - 0.85*falha_refrig - 0.30*desbalanceamento \
          + 0.18*(carga - CARGA_BASE) + rng.normal(0, 0.06, N)
pressao = np.where(parado, rng.normal(0.15, 0.05, N).clip(0, None), pressao)

# Eficiencia energetica (%): Pmec/Peletrica. Degrada com desgaste, sobrecarga,
# desbalanceamento e temperatura elevada (aumento da resistencia do enrolamento).
eficiencia = 91.5 - 9.0*degradacao - 7.5*np.clip(carga - 1.0, 0, None) \
             - 6.0*desbalanceamento - 0.09*np.clip(temperatura - 70, 0, None) \
             + rng.normal(0, 0.45, N)
eficiencia = np.where(parado, 0.0, np.clip(eficiencia, 40, 96))

# THD de tensao (%): harmonicos crescem com desbalanceamento, sobrecarga e desgaste
thd = 2.1 + 4.8*desbalanceamento + 3.2*np.clip(carga - 1.0, 0, None) \
      + 1.6*degradacao + rng.normal(0, 0.22, N)
thd = np.where(parado, rng.normal(0.4, 0.08, N).clip(0, None), np.clip(thd, 0.5, None))

# Corrente de partida (A): pico de inrush do ciclo. Vale o valor instantaneo
# durante o transitorio e o ultimo pico registrado no restante do ciclo.
# O inrush cresce com o desgaste ACUMULADO da maquina (nao apenas com a
# degradacao instantanea): a cada ciclo o pico de partida sobe um pouco mais.
desgaste_acumulado = np.zeros(N)
acum = 0.0
for c_ in range(1, ciclo_id.max() + 1):
    idxs = np.where(ciclo_id == c_)[0]
    if not len(idxs): continue
    acum += float(np.mean(degradacao[idxs])) * 0.9
    desgaste_acumulado[idxs] = acum
corrente_partida = np.zeros(N)
pico_atual = 0.0
for k in range(N):
    if regime[k] == "partida" and minutos_desde_partida[k] == 0:
        pico_atual = (6.2 + 1.9*desgaste_acumulado[k] + rng.normal(0, 0.18)) * 19.5
    corrente_partida[k] = pico_atual if pico_atual > 0 else 121.0

SINAIS_LIMPOS = dict(tensao_V=tensao, corrente_A=corrente, temperatura_C=temperatura,
                     rotacao_RPM=rotacao, vibracao_mm_s=vibracao, pressao_bar=pressao,
                     eficiencia_pct=eficiencia, thd_tensao_pct=thd,
                     corrente_partida_A=corrente_partida)

# ---------------------------------------------------------------------------
# 3. Rotulagem a partir da condicao fisica verdadeira
# ---------------------------------------------------------------------------
sobrecarga_rel = np.clip((carga - 0.98)/0.32, 0, 1)
termico_rel    = np.clip((temperatura - 75.0)/15.0, 0, 1)
mecanico_rel   = np.clip(degradacao/0.95, 0, 1)
desbal_rel     = np.clip((desbalanceamento - 0.20)/0.55, 0, 1)
indice = np.maximum.reduce([sobrecarga_rel, termico_rel, mecanico_rel, desbal_rel])
# anomalia multivariada: severidade reforcada quando dois modos coexistem
coexist = (np.array([sobrecarga_rel, termico_rel, mecanico_rel, desbal_rel]) > 0.25).sum(axis=0)
indice = np.clip(indice + 0.08*np.clip(coexist - 1, 0, None), 0, 1.3)
indice = np.where(parado, 0.0, indice)

label_anomalia = (indice > 0.34).astype(int)
classe_manutencao = np.where(indice > 0.68, "critico",
                      np.where(indice > 0.34, "alerta", "normal"))

# ---------------------------------------------------------------------------
# 4. Ruido gaussiano com SNR controlado (10 a 30 dB)
# ---------------------------------------------------------------------------
# O SNR varia por blocos de 200 minutos, emulando condicoes distintas de
# instrumentacao/EMI ao longo da operacao.
BLOCO = 200
snr_db = np.zeros(N)
for b in range(0, N, BLOCO):
    snr_db[b:b+BLOCO] = rng.uniform(10, 30)

SENSORES_RUIDOSOS = ["temperatura_C", "corrente_A", "vibracao_mm_s"]
sinais = {k: v.copy() for k, v in SINAIS_LIMPOS.items()}
for nome in SENSORES_RUIDOSOS:
    x = SINAIS_LIMPOS[nome]
    for b in range(0, N, BLOCO):
        seg = x[b:b+BLOCO]
        # SNR definido sobre a COMPONENTE VARIAVEL do sinal (variancia), pratica
        # usual em monitoramento de condicao: o nivel DC do sensor nao carrega
        # informacao de diagnostico e inflaria artificialmente a potencia do sinal.
        p_sinal = np.var(seg)
        p_ruido = p_sinal / (10 ** (snr_db[b]/10.0))
        sinais[nome][b:b+BLOCO] = seg + rng.normal(0, np.sqrt(p_ruido), len(seg))

# ---------------------------------------------------------------------------
# 5. Amostras adversariais: anomalias mascaradas por ruido
# ---------------------------------------------------------------------------
# Em ~18% das amostras anomalas a assinatura e atenuada em direcao a media da
# operacao normal e recebe ruido extra, produzindo padroes que "parecem" normais
# embora o rotulo (condicao fisica real) continue indicando falha.
adversarial = np.zeros(N, dtype=int)
idx_anom = np.where(label_anomalia == 1)[0]
n_adv = int(0.18*len(idx_anom))
idx_adv = rng.choice(idx_anom, size=n_adv, replace=False)
adversarial[idx_adv] = 1
mask_normal = (label_anomalia == 0) & (~parado)
media_normal = {k: float(np.mean(SINAIS_LIMPOS[k][mask_normal])) for k in SINAIS_LIMPOS}
for nome in ["temperatura_C", "corrente_A", "vibracao_mm_s", "pressao_bar",
             "eficiencia_pct", "thd_tensao_pct", "rotacao_RPM"]:
    lam = rng.uniform(0.72, 0.94, n_adv)     # intensidade do mascaramento
    sinais[nome][idx_adv] = (1 - lam)*sinais[nome][idx_adv] + lam*media_normal[nome]
    sinais[nome][idx_adv] += rng.normal(0, 0.35*np.std(SINAIS_LIMPOS[nome][mask_normal]), n_adv)

# ---------------------------------------------------------------------------
# 6. Drift temporal de calibracao dos sensores
# ---------------------------------------------------------------------------
# Vibracao: deriva de ganho (+12% ao longo dos 6.000 min), zerada apos as
# recalibracoes realizadas nas paradas programadas dos ciclos 4 e 7.
# Temperatura: deriva de offset (+2,5 C ao longo do periodo, sem recalibracao).
t_norm = np.arange(N)/N
drift_vib_ganho = 1.0 + 0.12*t_norm
recal = [np.where(ciclo_id == c)[0] for c in (4, 7)]
for idxs in recal:
    if len(idxs):
        k0 = idxs[-1]
        drift_vib_ganho[k0:] -= (drift_vib_ganho[k0] - 1.0)
drift_temp_offset = 2.5*t_norm
sinais["vibracao_mm_s"] = sinais["vibracao_mm_s"] * drift_vib_ganho
sinais["temperatura_C"] = sinais["temperatura_C"] + drift_temp_offset

# ---------------------------------------------------------------------------
# 6b. Saturacao nos limites fisicos dos transdutores (pos ruido/drift)
# ---------------------------------------------------------------------------
LIMITES = {"tensao_V": (190, 250), "corrente_A": (0.0, 60.0), "temperatura_C": (20.0, 140.0),
           "rotacao_RPM": (0.0, 1810.0), "vibracao_mm_s": (0.01, 25.0),
           "pressao_bar": (0.0, 10.0), "eficiencia_pct": (0.0, 96.0),
           "thd_tensao_pct": (0.1, 25.0), "corrente_partida_A": (0.0, 300.0)}
for nome, (lo_, hi_) in LIMITES.items():
    sinais[nome] = np.clip(sinais[nome], lo_, hi_)

# ---------------------------------------------------------------------------
# 7. Montagem do DataFrame
# ---------------------------------------------------------------------------
ts = pd.date_range("2026-04-06 06:00:00", periods=N, freq="1min")
df = pd.DataFrame({
    "timestamp": ts,
    "ciclo": ciclo_id,
    "tensao_V": np.round(sinais["tensao_V"], 2),
    "corrente_A": np.round(sinais["corrente_A"], 3),
    "temperatura_C": np.round(sinais["temperatura_C"], 2),
    "rotacao_RPM": np.round(sinais["rotacao_RPM"], 1),
    "vibracao_mm_s": np.round(sinais["vibracao_mm_s"], 3),
    "pressao_bar": np.round(sinais["pressao_bar"], 3),
    "eficiencia_pct": np.round(sinais["eficiencia_pct"], 2),
    "thd_tensao_pct": np.round(sinais["thd_tensao_pct"], 3),
    "corrente_partida_A": np.round(sinais["corrente_partida_A"], 1),
    "regime": regime,
    "snr_db": np.round(snr_db, 1),
    "adversarial": adversarial,
    "drift_ganho_vibracao": np.round(drift_vib_ganho, 4),
    "drift_offset_temperatura_C": np.round(drift_temp_offset, 3),
    "indice_condicao": np.round(indice, 4),
    "label_anomalia": label_anomalia,
    "classe_manutencao": classe_manutencao,
})
csv = os.path.join(DATA, "forzy_motor_sprint2.csv")
df.to_csv(csv, index=False)

# ---------------------------------------------------------------------------
# 8. Dicionario de dados
# ---------------------------------------------------------------------------
dic = pd.DataFrame([
    ["timestamp","data/hora","-","2026-04-06 06:00 → +6.000 min","Instante da leitura (1 leitura/min)."],
    ["ciclo","int","-","1 - 8","Identificador do ciclo de produção (partida → operação → parada programada)."],
    ["tensao_V","float","V","210 - 228","Tensão eficaz de alimentação (nominal 220 V)."],
    ["corrente_A","float","A","0,2 - 34","Corrente eficaz de linha (com ruído gaussiano de SNR 10-30 dB)."],
    ["temperatura_C","float","°C","28 - 105","Temperatura da carcaça (PT100), com inércia térmica, ruído e deriva de offset."],
    ["rotacao_RPM","float","RPM","0 - 1800","Rotação do eixo (4 polos / 60 Hz)."],
    ["vibracao_mm_s","float","mm/s","0,05 - 11","Vibração RMS ISO 10816, com ruído e deriva de ganho do acelerômetro."],
    ["pressao_bar","float","bar","0,1 - 6,5","Pressão do circuito de lubrificação/refrigeração. Cai com desgaste e falha de refrigeração."],
    ["eficiencia_pct","float","%","40 - 96","Eficiência energética instantânea (Pmec/Pelétrica). Zero durante a parada."],
    ["thd_tensao_pct","float","%","0,3 - 12","Distorção harmônica total de tensão. Cresce com desbalanceamento e sobrecarga."],
    ["corrente_partida_A","float","A","110 - 165","Pico de corrente de partida (inrush) do ciclo; cresce com o desgaste acumulado."],
    ["regime","categórico","-","normal | degradacao | sobrecarga | superaquecimento | multivariada | partida | parada_programada",
     "Regime gerador. Metadado de rastreabilidade — não é usado como variável de entrada."],
    ["snr_db","float","dB","10 - 30","Relação sinal-ruído aplicada ao bloco de 200 min (temperatura, corrente e vibração)."],
    ["adversarial","int","-","0 | 1","1 = anomalia mascarada por ruído (assinatura atenuada até se assemelhar à operação normal)."],
    ["drift_ganho_vibracao","float","-","1,00 - 1,05","Fator de deriva de ganho do acelerômetro: coeficiente de 12% por período, com recalibração nos ciclos 4 e 7 (deriva efetiva máxima de 4,4%)."],
    ["drift_offset_temperatura_C","float","°C","0 - 2,5","Deriva de offset acumulada do sensor de temperatura."],
    ["indice_condicao","float","-","0 - 1,3","Severidade física real usada para rotular. Metadado — não é usado como variável de entrada."],
    ["label_anomalia","int","-","0 | 1","Cenário 1: 0 = normal; 1 = anomalia."],
    ["classe_manutencao","categórico","-","normal | alerta | critico","Cenário 2: urgência de manutenção."],
], columns=["variavel","tipo","unidade","faixa_esperada","descricao"])
dic.to_csv(os.path.join(DATA, "dicionario_dados_sprint2.csv"), index=False)
with open(os.path.join(DATA, "dicionario_dados_sprint2.md"), "w", encoding="utf-8") as f:
    f.write("# Dicionário de dados - Sprint 2 (FORZY)\n\n| Variável | Tipo | Unidade | Faixa esperada | Descrição |\n|---|---|---|---|---|\n")
    for _, r in dic.iterrows():
        f.write(f"| `{r.variavel}` | {r.tipo} | {r.unidade} | {r.faixa_esperada} | {r.descricao} |\n")

print(f"Registros: {len(df)}  |  ciclos: {df.ciclo.nunique()}")
print("\nRegimes:\n", df.regime.value_counts().to_string())
print("\nCenario 1:\n", df.label_anomalia.value_counts().to_string())
print("\nCenario 2:\n", df.classe_manutencao.value_counts().to_string())
print(f"\nAmostras adversariais: {int(df.adversarial.sum())} "
      f"({100*df.adversarial.sum()/max(df.label_anomalia.sum(),1):.1f}% das anomalias)")
print(f"SNR: {df.snr_db.min():.1f} - {df.snr_db.max():.1f} dB")
print("\nEstatisticas:\n", df[["tensao_V","corrente_A","temperatura_C","rotacao_RPM","vibracao_mm_s",
                              "pressao_bar","eficiencia_pct","thd_tensao_pct","corrente_partida_A"]]
      .describe().round(2).to_string())
print(f"\nArquivo: {csv}")
