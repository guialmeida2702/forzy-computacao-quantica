# -*- coding: utf-8 -*-
"""
FORZY / Sprint 3 - Avaliacao da solucao integrada.

Executa o servico de inferencia sobre uma serie real de leituras (ciclos 7-8,
nunca vistos no treinamento) nos tres modos de execucao e mede:
  . acuracia / F1 fim a fim de cada cenario, ja atravessando todo o pipeline
    (buffer -> features -> PCA -> codificacao -> modelo);
  . latencia por etapa e latencia total (p50, p95, p99);
  . vazao sustentavel (inferencias por segundo) e folga em relacao a cadencia
    de 1 leitura/min por ativo.
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(BASE))
from sprint3.api.servico_inferencia import MotorInferenciaHibrido
from sprint3.api.features import SENSORES

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

RES, FIG = os.path.join(BASE,"results"), os.path.join(BASE,"figures")
for d in (RES, FIG): os.makedirs(d, exist_ok=True)
DS = os.path.abspath(os.path.join(BASE, "..", "sprint2", "data", "forzy_motor_sprint2.csv"))

N_AMOSTRAS = 2500      # cobre praticamente todo o hold-out (ciclos 7 e 8)
JANELA = 15
MODOS = ["classico", "quantico", "vqc"]

df = pd.read_csv(DS)
# apenas ciclos 7 e 8 (hold-out): nunca vistos no treinamento
teste = df[df.ciclo.isin([7, 8])].reset_index(drop=True)
passo = max(1, (len(teste) - JANELA) // N_AMOSTRAS)
posicoes = list(range(JANELA, len(teste), passo))[:N_AMOSTRAS]
print(f"dataset de teste: {len(teste)} leituras | {len(posicoes)} inferencias por modo")

motor = MotorInferenciaHibrido()
print("modelos carregados:", sorted(motor.modelos.keys()), "| VQC:", motor._vqc is not None)

registros, latencias = [], {}
for modo in MODOS:
    lat, y1v, y1p, y2v, y2p = [], [], [], [], []
    t_ini = time.perf_counter()
    for pos in posicoes:
        janela = teste.loc[pos-JANELA+1:pos, SENSORES].values
        r = motor.diagnosticar(janela, motor_id="MOTOR-220V-01", modo=modo)
        lat.append(r["latencia_ms"])
        y1v.append(int(teste.loc[pos, "label_anomalia"])); y1p.append(r["deteccao_anomalia"]["codigo"])
        y2v.append(teste.loc[pos, "classe_manutencao"]); y2p.append(r["predicao_manutencao"]["classe"])
    dur = time.perf_counter() - t_ini
    tot = np.array([l["total"] for l in lat])
    latencias[modo] = tot
    reg = {"modo": modo, "n_inferencias": len(posicoes),
           "latencia_media_ms": float(tot.mean()), "latencia_p50_ms": float(np.percentile(tot, 50)),
           "latencia_p95_ms": float(np.percentile(tot, 95)), "latencia_p99_ms": float(np.percentile(tot, 99)),
           "latencia_max_ms": float(tot.max()),
           "extracao_features_ms": float(np.mean([l["extracao_features"] for l in lat])),
           "cenario1_ms": float(np.mean([l["cenario1"] for l in lat])),
           "cenario2_ms": float(np.mean([l["cenario2"] for l in lat])),
           "vazao_infer_por_s": float(len(posicoes)/dur),
           "acuracia_cen1": float(accuracy_score(y1v, y1p)),
           "f1_cen1": float(f1_score(y1v, y1p, zero_division=0)),
           "acuracia_cen2": float(accuracy_score(y2v, y2p)),
           "f1_macro_cen2": float(f1_score(y2v, y2p, average="macro", zero_division=0)),
           "f1_macro_cen1": float(f1_score(y1v, y1p, average="macro", zero_division=0)),
           "matriz_cen1": confusion_matrix(y1v, y1p, labels=[0,1]).tolist(),
           "matriz_cen2": confusion_matrix(y2v, y2p, labels=["normal","alerta","critico"]).tolist(),
           "modelo_cen1": r["deteccao_anomalia"]["modelo"], "modelo_cen2": r["predicao_manutencao"]["modelo"]}
    # capacidade: 1 leitura/min por ativo -> quantos ativos um no suporta
    reg["ativos_suportados_por_no"] = int(reg["vazao_infer_por_s"] * 60)
    registros.append(reg)
    print(f"  {modo:9s} lat_media={reg['latencia_media_ms']:8.2f} ms  p95={reg['latencia_p95_ms']:8.2f} ms  "
          f"vazao={reg['vazao_infer_por_s']:6.2f}/s  F1(cen1)={reg['f1_cen1']:.4f}  "
          f"F1m(cen2)={reg['f1_macro_cen2']:.4f}", flush=True)

tab = pd.DataFrame(registros)
tab.round(4).to_csv(os.path.join(RES,"avaliacao_integrada.csv"), index=False)
json.dump(registros, open(os.path.join(RES,"avaliacao_integrada.json"),"w",encoding="utf-8"),
          indent=2, ensure_ascii=False)

# ------------------------------------------------------------------ figuras
CORES = {"classico": "#2A6EBB", "quantico": "#C2185B", "vqc": "#6A1B9A"}
fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))
x = np.arange(len(MODOS))
axes[0].bar(x, [r["latencia_media_ms"] for r in registros], 0.55,
            yerr=[[0]*len(MODOS), [r["latencia_p95_ms"]-r["latencia_media_ms"] for r in registros]],
            capsize=5, color=[CORES[m] for m in MODOS])
for i, r in enumerate(registros):
    axes[0].text(i, r["latencia_p95_ms"]*1.03, f"média {r['latencia_media_ms']:.0f} ms\np95 {r['latencia_p95_ms']:.0f} ms",
                 ha="center", fontsize=7.5)
axes[0].set_yscale("log"); axes[0].set_ylabel("Latência por inferência (ms) - escala log")
axes[0].set_xticks(x); axes[0].set_xticklabels(MODOS); axes[0].grid(alpha=0.3, axis="y", which="both")
axes[0].set_title("Latência fim a fim por modo", fontsize=10)

larg = 0.26
axes[1].bar(x-larg, [r["extracao_features_ms"] for r in registros], larg, label="extração de features", color="#F9A825")
axes[1].bar(x,      [r["cenario1_ms"] for r in registros], larg, label="cenário 1 (anomalia)", color="#2A6EBB")
axes[1].bar(x+larg, [r["cenario2_ms"] for r in registros], larg, label="cenário 2 (manutenção)", color="#C2185B")
axes[1].set_yscale("log"); axes[1].set_ylabel("Tempo medio por etapa (ms) - escala log")
axes[1].set_xticks(x); axes[1].set_xticklabels(MODOS); axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, axis="y", which="both"); axes[1].set_title("Decomposição da latência", fontsize=10)

axes[2].bar(x-0.19, [r["f1_cen1"] for r in registros], 0.38, label="F1 - cenário 1", color="#2E7D32")
axes[2].bar(x+0.19, [r["f1_macro_cen2"] for r in registros], 0.38, label="F1 macro - cenário 2", color="#FF8F00")
for i, r in enumerate(registros):
    axes[2].text(i-0.19, r["f1_cen1"]+0.015, f"{r['f1_cen1']:.3f}", ha="center", fontsize=7.5)
    axes[2].text(i+0.19, r["f1_macro_cen2"]+0.015, f"{r['f1_macro_cen2']:.3f}", ha="center", fontsize=7.5)
axes[2].set_ylim(0,1.12); axes[2].set_xticks(x); axes[2].set_xticklabels(MODOS)
axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3, axis="y")
axes[2].set_title("Qualidade fim a fim (ciclos 7-8, nao vistos)", fontsize=10)
fig.suptitle("Avaliação da solucao integrada - FORZY Digital Twin (Sprint 3)", fontsize=11.5)
plt.tight_layout(rect=[0,0,1,0.93])
plt.savefig(os.path.join(FIG,"s3_avaliacao_integrada.png"), dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(7.6, 4.2))
for m in MODOS:
    ax.hist(latencias[m], bins=40, alpha=0.55, label=f"{m} (mediana {np.median(latencias[m]):.1f} ms)",
            color=CORES[m])
ax.set_xscale("log"); ax.set_xlabel("Latência por inferência (ms) - escala log")
ax.set_ylabel("frequência"); ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
ax.set_title("Distribuição da latência de inferência por modo de execução", fontsize=10.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"s3_distribuicao_latencia.png"), dpi=160); plt.close()

print("\n", tab[["modo","latencia_media_ms","latencia_p95_ms","vazao_infer_por_s",
                 "ativos_suportados_por_no","f1_cen1","f1_macro_cen2"]].round(3).to_string(index=False))
