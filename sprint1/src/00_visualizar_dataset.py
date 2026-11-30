# -*- coding: utf-8 -*-
"""FORZY / Sprint 1 - Visualizacao e caracterizacao do dataset."""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES, FIG = (os.path.join(BASE, d) for d in ("data", "results", "figures"))
df = pd.read_csv(os.path.join(DATA, "forzy_motor_sprint1.csv"), parse_dates=["timestamp"])
SENS = ["tensao_V", "corrente_A", "temperatura_C", "rotacao_RPM", "vibracao_mm_s"]
ROT = {"tensao_V": "Tensão (V)", "corrente_A": "Corrente (A)", "temperatura_C": "Temperatura (°C)",
       "rotacao_RPM": "Rotação (RPM)", "vibracao_mm_s": "Vibração (mm/s)"}
COR_REG = {"normal": "#DCEFDC", "degradacao": "#FFF0C2", "sobrecarga": "#FFD6D6",
           "superaquecimento": "#FFC9A8", "parada": "#E0E0E0"}
NOME_REG = {"normal": "operação normal", "degradacao": "degradação gradual",
            "sobrecarga": "sobrecarga", "superaquecimento": "superaquecimento",
            "parada": "parada programada"}

# --- series temporais com faixas de regime ---------------------------------
fig, axes = plt.subplots(5, 1, figsize=(11.5, 11.0), sharex=True)
x = np.arange(len(df))
for ax, c in zip(axes, SENS):
    ax.plot(x, df[c], lw=0.75, color="#1A237E")
    ax.set_ylabel(ROT[c], fontsize=9); ax.grid(alpha=0.25)
ini = 0
for i in range(1, len(df)+1):
    if i == len(df) or df.regime.iloc[i] != df.regime.iloc[ini]:
        for ax in axes:
            ax.axvspan(ini, i, color=COR_REG[df.regime.iloc[ini]], alpha=0.55, zorder=0)
        ini = i
axes[-1].set_xlabel("Minuto de operação (1 leitura/min)")
from matplotlib.patches import Patch
axes[0].legend(handles=[Patch(facecolor=v, label=NOME_REG[k]) for k, v in COR_REG.items()],
               ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.42))
fig.suptitle("Dataset sintético FORZY - motor industrial 220 V (1.500 min)", fontsize=12, y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.955])
plt.savefig(os.path.join(FIG, "s1_series_temporais.png"), dpi=150); plt.close()

# --- distribuicoes por classe ----------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.6))
ordem = ["normal", "alerta", "critico"]
cores = {"normal": "#2E7D32", "alerta": "#F9A825", "critico": "#C62828"}
for ax, c in zip(axes, SENS):
    dados = [df.loc[df.classe_manutencao == k, c].values for k in ordem]
    bp = ax.boxplot(dados, tick_labels=[("crítico" if k=="critico" else k) for k in ordem], patch_artist=True, widths=0.6, showfliers=False)
    for patch, k in zip(bp["boxes"], ordem):
        patch.set_facecolor(cores[k]); patch.set_alpha(0.65)
    for med in bp["medians"]: med.set_color("black")
    ax.set_title(ROT[c], fontsize=9.5); ax.grid(alpha=0.25, axis="y")
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Distribuição dos sensores por classe de urgência de manutenção", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig(os.path.join(FIG, "s1_distribuicoes_classe.png"), dpi=150); plt.close()

# --- correlacao -------------------------------------------------------------
corr = df[SENS].corr()
fig, ax = plt.subplots(figsize=(5.6, 4.8))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(5)); ax.set_xticklabels([ROT[c] for c in SENS], rotation=35, ha="right", fontsize=8)
ax.set_yticks(range(5)); ax.set_yticklabels([ROT[c] for c in SENS], fontsize=8)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(corr.values[i,j]) > 0.6 else "black")
ax.set_title("Matriz de correlação de Pearson - sensores", fontsize=10)
plt.colorbar(im, ax=ax); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_correlacao.png"), dpi=150); plt.close()

# --- estatisticas para o relatorio -----------------------------------------
desc = df[SENS].describe().T[["mean", "std", "min", "50%", "max"]].round(2)
desc.to_csv(os.path.join(RES, "estatisticas_dataset_sprint1.csv"))
por_classe = df.groupby("classe_manutencao")[SENS].mean().round(2)
por_classe.to_csv(os.path.join(RES, "medias_por_classe_sprint1.csv"))
resumo = {
    "n_registros": int(len(df)),
    "periodo": [str(df.timestamp.min()), str(df.timestamp.max())],
    "frequencia": "1 leitura/minuto",
    "regimes": df.regime.value_counts().to_dict(),
    "cenario1": df.label_anomalia.value_counts().to_dict(),
    "cenario2": df.classe_manutencao.value_counts().to_dict(),
    "estatisticas": desc.to_dict(orient="index"),
    "medias_por_classe": por_classe.to_dict(orient="index"),
    "correlacao": corr.round(3).to_dict(),
}
json.dump(resumo, open(os.path.join(RES, "resumo_dataset_sprint1.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(desc.to_string()); print(); print(por_classe.to_string())
print("\nfiguras + resumo gerados")
