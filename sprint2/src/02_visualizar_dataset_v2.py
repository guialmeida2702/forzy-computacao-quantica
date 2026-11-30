# -*- coding: utf-8 -*-
"""FORZY / Sprint 2 - Caracterizacao do dataset refinado (ruido, adversarial, drift)."""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES, FIG = (os.path.join(BASE, d) for d in ("data","results","figures"))
for d in (RES, FIG): os.makedirs(d, exist_ok=True)
df = pd.read_csv(os.path.join(DATA,"forzy_motor_sprint2.csv"), parse_dates=["timestamp"])

SENS = ["tensao_V","corrente_A","temperatura_C","rotacao_RPM","vibracao_mm_s",
        "pressao_bar","eficiencia_pct","thd_tensao_pct","corrente_partida_A"]
ROT = {"tensao_V":"Tensão (V)","corrente_A":"Corrente (A)","temperatura_C":"Temperatura (°C)",
       "rotacao_RPM":"Rotação (RPM)","vibracao_mm_s":"Vibração (mm/s)","pressao_bar":"Pressão (bar)",
       "eficiencia_pct":"Eficiência (%)","thd_tensao_pct":"THD de tensão (%)",
       "corrente_partida_A":"Corrente de partida (A)"}
COR = {"normal":"#DCEFDC","degradacao":"#FFF0C2","sobrecarga":"#FFD6D6",
       "superaquecimento":"#FFC9A8","multivariada":"#E1BEE7","partida":"#B3E5FC",
       "parada_programada":"#E0E0E0"}
NOME = {"normal":"operação normal","degradacao":"degradação gradual","sobrecarga":"sobrecarga",
        "superaquecimento":"superaquecimento","multivariada":"anomalia multivariada",
        "partida":"partida","parada_programada":"parada programada"}

# --- 1. series temporais completas -----------------------------------------
fig, axes = plt.subplots(9, 1, figsize=(13.5, 16.5), sharex=True)
for ax, c in zip(axes, SENS):
    ax.plot(np.arange(len(df)), df[c], lw=0.5, color="#1A237E")
    ax.set_ylabel(ROT[c], fontsize=8.5); ax.grid(alpha=0.22)
ini = 0
for i in range(1, len(df)+1):
    if i == len(df) or df.regime.iloc[i] != df.regime.iloc[ini]:
        for ax in axes: ax.axvspan(ini, i, color=COR[df.regime.iloc[ini]], alpha=0.5, zorder=0)
        ini = i
axes[-1].set_xlabel("Minuto de operação (1 leitura/min)")
axes[0].legend(handles=[Patch(facecolor=v,label=NOME[k]) for k,v in COR.items()],
               ncol=7, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5,1.75))
fig.suptitle("Dataset refinado FORZY - Sprint 2: 6.000 leituras, 9 sensores, 8 ciclos de producao",
             fontsize=12, y=0.995)
plt.tight_layout(rect=[0,0,1,0.972])
plt.savefig(os.path.join(FIG,"s2_series_temporais.png"), dpi=140); plt.close()

# --- 2. ruido: SNR por bloco e efeito na vibracao --------------------------
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
axes[0].step(np.arange(len(df)), df.snr_db, color="#00695C", lw=1.0)
axes[0].set_ylabel("SNR aplicado (dB)"); axes[0].grid(alpha=0.3)
axes[0].set_title("Ruído gaussiano por blocos de 200 min (SNR 10-30 dB) em temperatura, corrente e vibração")
axes[1].plot(np.arange(len(df)), df.vibracao_mm_s, lw=0.5, color="#1A237E", label="vibração medida")
adv = df.adversarial == 1
axes[1].scatter(np.where(adv)[0], df.vibracao_mm_s[adv], s=6, color="#D32F2F",
                label=f"amostras adversariais (n={int(adv.sum())})", zorder=3)
axes[1].set_ylabel("Vibração (mm/s)"); axes[1].set_xlabel("Minuto de operação")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"s2_ruido_adversarial.png"), dpi=150); plt.close()

# --- 3. drift de calibracao -------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(df.drift_ganho_vibracao, color="#C2185B", lw=1.4, label="ganho do acelerômetro (fator)")
ax.set_ylabel("Fator de ganho (vibração)", color="#C2185B"); ax.tick_params(axis="y", labelcolor="#C2185B")
ax2 = ax.twinx()
ax2.plot(df.drift_offset_temperatura_C, color="#2A6EBB", lw=1.4, label="offset do PT100 (C)")
ax2.set_ylabel("Offset acumulado (C)", color="#2A6EBB"); ax2.tick_params(axis="y", labelcolor="#2A6EBB")
ax.set_xlabel("Minuto de operação")
ax.set_title("Drift temporal de calibração dos sensores (recalibrações nos ciclos 4 e 7)")
ax.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIG,"s2_drift_sensores.png"), dpi=150); plt.close()

# --- 4. adversarial x anomalia normal: separabilidade ----------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
grupos = [("Normal", df.label_anomalia == 0, "#2E7D32"),
          ("Anomalia visivel", (df.label_anomalia == 1) & (df.adversarial == 0), "#C62828"),
          ("Anomalia adversarial", df.adversarial == 1, "#F9A825")]
for ax, c in zip(axes, ["temperatura_C","vibracao_mm_s","eficiencia_pct"]):
    for nome, m, cor in grupos:
        ax.hist(df.loc[m, c], bins=45, alpha=0.55, label=nome, color=cor, density=True)
    ax.set_xlabel(ROT[c]); ax.set_ylabel("densidade"); ax.grid(alpha=0.25)
axes[0].legend(fontsize=8)
fig.suptitle("Amostras adversariais: a assinatura de falha e mascarada ate a faixa de operação normal", fontsize=11)
plt.tight_layout(rect=[0,0,1,0.9]); plt.savefig(os.path.join(FIG,"s2_adversarial_distribuicoes.png"), dpi=150); plt.close()

# --- 5. correlacao ----------------------------------------------------------
corr = df[SENS].corr()
fig, ax = plt.subplots(figsize=(7.0, 6.0))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(SENS))); ax.set_xticklabels([ROT[c] for c in SENS], rotation=40, ha="right", fontsize=7.5)
ax.set_yticks(range(len(SENS))); ax.set_yticklabels([ROT[c] for c in SENS], fontsize=7.5)
for i in range(len(SENS)):
    for j in range(len(SENS)):
        ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(corr.values[i,j])>0.6 else "black")
ax.set_title("Correlação de Pearson - 9 sensores (Sprint 2)", fontsize=10)
plt.colorbar(im, ax=ax); plt.tight_layout()
plt.savefig(os.path.join(FIG,"s2_correlacao.png"), dpi=150); plt.close()

# --- resumo -----------------------------------------------------------------
desc = df[SENS].describe().T[["mean","std","min","50%","max"]].round(2)
desc.to_csv(os.path.join(RES,"estatisticas_dataset_sprint2.csv"))
resumo = {
    "n_registros": int(len(df)), "n_ciclos": int(df.ciclo.nunique()),
    "periodo": [str(df.timestamp.min()), str(df.timestamp.max())],
    "regimes": df.regime.value_counts().to_dict(),
    "cenario1": {str(k): int(v) for k, v in df.label_anomalia.value_counts().items()},
    "cenario2": df.classe_manutencao.value_counts().to_dict(),
    "n_adversarial": int(df.adversarial.sum()),
    "pct_adversarial_das_anomalias": round(100*df.adversarial.sum()/df.label_anomalia.sum(), 2),
    "snr_db": [float(df.snr_db.min()), float(df.snr_db.max())],
    "drift_ganho_vibracao_max": float(df.drift_ganho_vibracao.max()),
    "drift_offset_temp_max": float(df.drift_offset_temperatura_C.max()),
    "estatisticas": desc.to_dict(orient="index"),
    "medias_por_classe": df.groupby("classe_manutencao")[SENS].mean().round(2).to_dict(orient="index"),
}
json.dump(resumo, open(os.path.join(RES,"resumo_dataset_sprint2.json"),"w",encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(desc.to_string()); print("\nfiguras + resumo do Sprint 2 gerados")
