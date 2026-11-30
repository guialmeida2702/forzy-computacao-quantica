# -*- coding: utf-8 -*-
"""FORZY / Sprint 3 - Diagrama da arquitetura de integracao end-to-end."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)

fig, ax = plt.subplots(figsize=(16.5, 9.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

CAMADAS = [
    ("1. AQUISIÇÃO (borda / chão de fábrica)", 2.0, 17.5, "#E3F2FD", "#1565C0"),
    ("2. INGESTÃO E BUFFER", 20.5, 15.0, "#E8F5E9", "#2E7D32"),
    ("3. PRÉ-PROCESSAMENTO", 36.5, 16.0, "#FFF8E1", "#F9A825"),
    ("4. INFERÊNCIA HÍBRIDA", 53.5, 21.0, "#FCE4EC", "#C2185B"),
    ("5. PERSISTÊNCIA + API + CONSUMO", 75.5, 22.5, "#EDE7F6", "#5E35B1"),
]
for titulo, x, w, cor, borda in CAMADAS:
    ax.add_patch(FancyBboxPatch((x, 16), w, 74, boxstyle="round,pad=0.4,rounding_size=1.2",
                                facecolor=cor, edgecolor=borda, linewidth=1.6, zorder=1))
    ax.text(x + w/2, 92.2, titulo, ha="center", va="center", fontsize=9.6,
            fontweight="bold", color=borda)

def caixa(x, y, w, h, texto, cor="#FFFFFF", borda="#37474F", fs=8.0, negrito=False, zorder=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                facecolor=cor, edgecolor=borda, linewidth=1.2, zorder=zorder))
    ax.text(x + w/2, y + h/2, texto, ha="center", va="center", fontsize=fs,
            fontweight="bold" if negrito else "normal", color="#1B1B1B", zorder=zorder+1)

def seta(x1, y1, x2, y2, cor="#37474F", estilo="-|>", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=estilo, mutation_scale=14,
                                 color=cor, linewidth=lw, linestyle=ls,
                                 connectionstyle="arc3,rad=0.0", zorder=6))

# ---- 1. aquisicao ----------------------------------------------------------
caixa(3.2, 74, 15.2, 9, "Motor de indução 220 V / 7,5 kW\n(ativo físico FORZY)", "#BBDEFB", "#1565C0", 8.3, True)
caixa(3.2, 55, 15.2, 16.5,
      "Instrumentação (9 canais)\n\ntensão . corrente . temperatura\nrotação . vibração . pressão\neficiência . THD . corrente de partida\n\n1 leitura/min por canal",
      "#FFFFFF", "#1565C0", 7.6)
caixa(3.2, 42, 15.2, 10, "CLP / Gateway IoT industrial\nOPC-UA  |  MQTT sobre TLS", "#FFFFFF", "#1565C0", 7.9)
caixa(3.2, 27, 15.2, 12, "Validação de qualidade na borda\nfaixa física . taxa de amostragem\ncarimbo de tempo . sensor offline", "#FFFFFF", "#1565C0", 7.5)
seta(10.8, 74, 10.8, 71.7); seta(10.8, 55, 10.8, 52.2); seta(10.8, 42, 10.8, 39.2)

# ---- 2. ingestao -----------------------------------------------------------
caixa(21.5, 71, 13, 12, "Broker de mensagens\n(MQTT / OPC-UA client)\ncoletor de telemetria", "#C8E6C9", "#2E7D32", 7.9, True)
caixa(21.5, 55, 13, 13, "Série temporal bruta\n(TimescaleDB / InfluxDB)\nretenção de 90 dias", "#FFFFFF", "#2E7D32", 7.9)
caixa(21.5, 38, 13, 14, "Buffer deslizante\njanela = 15 min\npasso = 1 min\n(sobreposição 93%)", "#FFFFFF", "#2E7D32", 7.9)
caixa(21.5, 24, 13, 11, "Tratamento de lacunas\ne padding causal\n(< 15 leituras)", "#FFFFFF", "#2E7D32", 7.6)
seta(28, 71, 28, 68.2); seta(28, 55, 28, 52.2); seta(28, 38, 28, 35.2)

# ---- 3. pre-processamento --------------------------------------------------
caixa(37.5, 70, 14, 13, "Extração de features clássicas\n72 descritores = 9 sensores x 8\n(média, RMS, curtose, inclinacao,\namplitude, FFT: entropia e alta freq.)", "#FFECB3", "#F9A825", 7.3, True)
caixa(37.5, 55, 14, 11, "Normalização\nStandardScaler\n(estatísticas do treino)", "#FFFFFF", "#F9A825", 7.9)
caixa(37.5, 41, 14, 11, "Redução de dimensionalidade\nPCA -> 4 componentes\n(= número de qubits)", "#FFFFFF", "#F9A825", 7.9)
caixa(37.5, 26, 14, 12, "Codificação angular\nMinMaxScaler -> [0, pi/2]\nfaixa calibrada no Sprint 2\n(evita concentração de kernel)", "#FFFFFF", "#F9A825", 7.4)
seta(44.5, 70, 44.5, 66.2); seta(44.5, 55, 44.5, 52.2); seta(44.5, 41, 44.5, 38.2)

# ---- 4. inferencia ---------------------------------------------------------
caixa(54.5, 78, 19, 9, "Roteador de modo de execução\nclassico | quântico | vqc | auto", "#F8BBD0", "#C2185B", 8.0, True)
caixa(54.5, 62, 9, 13, "RAMO CLÁSSICO\n\nRandom Forest\n300 árvores\nSMOTE no treino", "#FFFFFF", "#1565C0", 7.4, True)
caixa(64.5, 62, 9, 13, "RAMO QUÂNTICO\n\nQSVC + ZZFeatureMap\n4 qubits, reps=2\nVQC RealAmplitudes", "#FFFFFF", "#C2185B", 7.4, True)
caixa(64.5, 51, 9, 9, "Qiskit — vetor\nde estado\n(validado no Aer)", "#F3E5F5", "#6A1B9A", 7.2)
caixa(54.5, 51, 9, 9, "scikit-learn\n1.8", "#E3F2FD", "#1565C0", 7.3)
caixa(54.5, 36, 19, 12, "Fusão e pós-processamento\ncenário 1: anomalia (0/1) + P(anomalia)\ncenário 2: normal | alerta | crítico\nrisco = 0,5.P(alerta) + 1,0.P(crítico)", "#FFFFFF", "#C2185B", 7.4)
caixa(54.5, 22, 19, 11, "Salvaguarda operacional\nfallback clássico automatico\norcamento de latência 2.000 ms", "#FFFFFF", "#C2185B", 7.4)
seta(64, 78, 59, 75.2); seta(64, 78, 69, 75.2)
seta(59, 62, 59, 60.2, "#455A64"); seta(69, 62, 69, 60.2, "#455A64")
seta(59, 51, 61, 48.2, "#455A64"); seta(69, 51, 67, 48.2, "#455A64")
seta(64, 36, 64, 33.2)

# ---- 5. persistencia + API + consumo ---------------------------------------
caixa(76.5, 76, 20.5, 11, "Persistência dos resultados\nSQLite (POC) / PostgreSQL (produção)\nid, hash da entrada, versão do modelo", "#D1C4E9", "#5E35B1", 7.6, True)
caixa(76.5, 60, 20.5, 13, "API REST - FastAPI\nPOST /v1/predição\nPOST /v1/predição/lote\nGET /v1/histórico  |  GET /saude  |  /docs", "#FFFFFF", "#5E35B1", 7.6, True)
caixa(76.5, 44, 9.7, 13, "Dashboard\nStreamlit\nindicadores,\nalertas,\nhistorico", "#FFFFFF", "#5E35B1", 7.5)
caixa(87.3, 44, 9.7, 13, "Integrações\nCMMS / ordem\nde serviço,\nalertas\n(e-mail, MQTT)", "#FFFFFF", "#5E35B1", 7.5)
caixa(76.5, 26, 20.5, 15, "Monitoramento do modelo\n. deriva de dados e de conceito (PSI/KS)\n. taxa de fallback e latência p95\n. realimentacao do tecnico de manutenção\n. gatilho de retreinamento", "#FFFFFF", "#5E35B1", 7.4)
seta(86.7, 76, 86.7, 73.2); seta(81.4, 60, 81.4, 57.2); seta(92.1, 60, 92.1, 57.2)
seta(86.7, 44, 86.7, 41.2)

# ---- fluxo entre camadas (leitura da esquerda para a direita) --------------
for x1, x2 in [(19.6, 20.4), (35.6, 36.4), (52.6, 53.4), (74.6, 75.4)]:
    ax.add_patch(FancyArrowPatch((x1 - 1.0, 53), (x2 + 1.0, 53), arrowstyle="-|>",
                                 mutation_scale=26, color="#37474F", linewidth=3.2, zorder=9))

# ---- faixa de governanca ---------------------------------------------------
ax.add_patch(FancyBboxPatch((2.0, 3.5), 95, 10, boxstyle="round,pad=0.4,rounding_size=1.2",
                            facecolor="#ECEFF1", edgecolor="#37474F", linewidth=1.6, zorder=1))
ax.text(4.0, 11.4, "GOVERNANÇA TRANSVERSAL", fontsize=9.4, fontweight="bold", color="#263238", va="center")
ax.text(4.0, 7.0,
        "Procedência e qualidade do dado (contrato de sensores, calibração, drift)   |   "
        "Versionamento e registro de modelos (manifesto versionado, semente 42, métricas de aceitação)   |   "
        "Rastreabilidade fim a fim (id de inferência, hash da entrada, modelo responsável)\n"
        "LGPD: telemetria de ativo, sem dado pessoal; identificação do operador pseudonimizada nos logs   |   "
        "Responsabilidade: o alerta é apoio à decisão - a ordem de parada permanece com a engenharia de manutenção",
        fontsize=7.6, color="#263238", va="center")

ax.text(50, 97.5, "FORZY - Digital Twin de motores industriais 220 V | Arquitetura de integracao end-to-end com inferência hibrida (clássico + QML)",
        ha="center", fontsize=12.2, fontweight="bold", color="#1B1B1B")
ax.text(50, 94.6, "Computação Quântica e IA | turma 2TIAPY - 2026 | Guilherme Almeida - RM 563972",
        ha="center", fontsize=8.8, color="#546E7A")

plt.tight_layout()
plt.savefig(os.path.join(FIG, "s3_arquitetura_end_to_end.png"), dpi=170, bbox_inches="tight")
plt.close()
print("diagrama gerado:", os.path.join(FIG, "s3_arquitetura_end_to_end.png"))
