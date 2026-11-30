# -*- coding: utf-8 -*-
"""
FORZY / Sprint 2 - Benchmarking: classico x hibrido x quantico puro.

Tres familias de modelos, dois cenarios:
  * CLASSICO     : 72 features classicas (janela de 15 min) -> modelo sklearn
  * HIBRIDO      : 72 features classicas -> PCA(4) -> SMOTE -> angle encoding -> QSVC
  * QUANTICO PURO: 9 leituras instantaneas -> PCA(4) -> SMOTE -> angle encoding -> QSVC
                   (equivalente ao pipeline do Sprint 1, sem extracao de features)

Protocolo: hold-out por ciclo de producao (treino ciclos 1-6, teste ciclos 7-8).
Todos os modelos usam o MESMO subconjunto de treino (1.000 janelas) para que a
comparacao seja pareada; a coluna adicional mostra o classico treinado com o
conjunto de treino completo.
"""
import os, sys, json, time, warnings, pickle
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.utils import algorithm_globals

SEED = 42; np.random.seed(SEED); algorithm_globals.random_seed = SEED
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAIZ = os.path.dirname(BASE)
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)
from forzy_qml.features import ExtratorFeaturesClassicas  # noqa: E402
DATA, RES, FIG = (os.path.join(BASE,d) for d in ("data","results","figures"))
MOD = os.path.join(BASE, "modelos"); os.makedirs(MOD, exist_ok=True)
N_QUBITS, N_TREINO_Q = 4, 1000

cal = json.load(open(os.path.join(RES,"calibracao_quantica.json"), encoding="utf-8"))
LO, HI = cal["faixa_adotada"]["lo"], cal["faixa_adotada"]["hi"]
FM_NOME = max(cal["feature_maps"], key=lambda r: r["AUC"])["modelo"]
print(f"Faixa angular adotada: {cal['faixa_adotada']['nome']}  |  melhor feature map: {FM_NOME}")

def feature_map():
    """ZZFeatureMap = angle embedding com correlacoes de 2a ordem (reps=2)."""
    return ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear")

# ---------------------------------------------------------------------------
# O pipeline hibrido recebe a JANELA BRUTA (15 min x 9 sensores achatados) e a
# extracao de caracteristicas e o primeiro passo do Pipeline, exatamente como
# especificado pelo enunciado (ClassicalFeatureExtractor -> ... -> QuantumClassifier).
INFO = json.load(open(os.path.join(RES,"info_features.json"), encoding="utf-8"))
JANELA = int(INFO["janela_min"])
F  = np.load(os.path.join(DATA,"janelas_brutas.npy")).astype(float)
IN = np.load(os.path.join(DATA,"leituras_instantaneas.npy"))
y1 = np.load(os.path.join(DATA,"y_cenario1.npy"))
y2s = np.load(os.path.join(DATA,"y_cenario2.npy"), allow_pickle=True)
le = LabelEncoder().fit(["normal","alerta","critico"]); CLASSES = list(le.classes_)
y2 = le.transform(y2s)
meta = pd.read_csv(os.path.join(DATA,"metadados_janelas.csv"))
m_te = (meta["conjunto"] == "teste").values
adv_te = meta.loc[m_te, "adversarial"].values
snr_te = meta.loc[m_te, "snr_db"].values

idx_tr_all = np.where(~m_te)[0]
idx_te = np.where(m_te)[0]
idx_tr, _ = train_test_split(idx_tr_all, train_size=N_TREINO_Q, random_state=SEED,
                             stratify=y1[idx_tr_all])
print(f"treino pareado={len(idx_tr)}  treino completo={len(idx_tr_all)}  teste={len(idx_te)}")
print(f"cen.1 treino: {np.bincount(y1[idx_tr]).tolist()} | teste: {np.bincount(y1[idx_te]).tolist()}")
print(f"cen.2 treino: {np.bincount(y2[idx_tr]).tolist()} | teste: {np.bincount(y2[idx_te]).tolist()} ({CLASSES})")

def pipe_classico(modelo):
    """ExtratorFeaturesClassicas -> StandardScaler -> SMOTE -> modelo classico."""
    return ImbPipeline([("extrator", ExtratorFeaturesClassicas(janela=JANELA)),
                        ("std", StandardScaler()),
                        ("smote", SMOTE(random_state=SEED, k_neighbors=5)),
                        ("clf", modelo)])

def pipe_quantico(com_extrator=True):
    """ExtratorFeaturesClassicas -> StandardScaler -> PCA(4) -> SMOTE -> angle -> QSVC.

    com_extrator=False monta o ramo 'quantico puro', que consome a leitura
    instantanea dos 9 sensores sem extracao de caracteristicas.
    """
    passos = []
    if com_extrator:
        passos.append(("extrator", ExtratorFeaturesClassicas(janela=JANELA)))
    passos += [("std", StandardScaler()),
               ("pca", PCA(N_QUBITS, random_state=SEED)),
               ("smote", SMOTE(random_state=SEED, k_neighbors=5)),
               ("ang", MinMaxScaler((LO, HI))),
               ("qsvc", QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=feature_map()),
                             C=1.0, probability=True, random_state=SEED))]
    return ImbPipeline(passos)

def avaliar(nome, familia, pipe, Xtr, ytr, Xte, yte, binario):
    t0 = time.time(); pipe.fit(Xtr, ytr); t_tr = time.time() - t0
    t0 = time.time(); pred = pipe.predict(Xte); t_inf = time.time() - t0
    if binario:
        score = (pipe.decision_function(Xte) if hasattr(pipe, "decision_function")
                 else pipe.predict_proba(Xte)[:, 1])
        auc = float(roc_auc_score(yte, score))
    else:
        proba = pipe.predict_proba(Xte) if hasattr(pipe, "predict_proba") else None
        auc = float(roc_auc_score(yte, proba, multi_class="ovr", average="macro")) if proba is not None else float("nan")
        score = None
    r = {"modelo": nome, "familia": familia,
         "acuracia": float(accuracy_score(yte, pred)),
         "auc_roc": auc,
         "f1_macro": float(f1_score(yte, pred, average="macro", zero_division=0)),
         "precisao_macro": float(precision_score(yte, pred, average="macro", zero_division=0)),
         "recall_macro": float(recall_score(yte, pred, average="macro", zero_division=0)),
         "tempo_treino_s": round(t_tr, 3),
         "tempo_inferencia_ms_amostra": round(1000*t_inf/len(yte), 4),
         "matriz_confusao": confusion_matrix(yte, pred).tolist()}
    if binario:
        r.update({"precisao": float(precision_score(yte, pred, zero_division=0)),
                  "recall": float(recall_score(yte, pred, zero_division=0)),
                  "f1": float(f1_score(yte, pred, zero_division=0))})
        alvos = ["normal","anomalia"]
    else:
        alvos = CLASSES
    rep = classification_report(yte, pred, target_names=alvos, output_dict=True, zero_division=0)
    r["por_classe"] = {c: {k: float(v) for k, v in rep[c].items()} for c in alvos}
    print(f"  {nome:52s} F1m={r['f1_macro']:.4f} AUC={auc:.4f} "
          f"t_tr={t_tr:7.2f}s t_inf={r['tempo_inferencia_ms_amostra']:.3f}ms", flush=True)
    return r, pred, score

# ===========================================================================
resultados = {"config": {"seed": SEED, "n_qubits": N_QUBITS, "n_treino_pareado": int(len(idx_tr)),
                         "n_treino_completo": int(len(idx_tr_all)), "n_teste": int(len(idx_te)),
                         "faixa_angular": cal["faixa_adotada"]["nome"],
                         "feature_map": "ZZFeatureMap(reps=2, linear)",
                         "protocolo": "hold-out por ciclo (treino 1-6, teste 7-8)",
                         "classes_cen2": CLASSES,
                         "balanceamento": "SMOTE aplicado somente ao conjunto de treino"}}
preds = {}

print("\n=== CENARIO 1 - deteccao de anomalias ===")
c1 = []
for nome, mdl in [("SVM-RBF (clássico)", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED)),
                  ("Random Forest (clássico)", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
                  ("Rede Neural MLP (clássico)", MLPClassifier(hidden_layer_sizes=(64,32), max_iter=800, random_state=SEED))]:
    r, p, s = avaliar(nome, "classico", pipe_classico(mdl), F[idx_tr], y1[idx_tr], F[idx_te], y1[idx_te], True)
    c1.append(r); preds[nome] = (p, s)
r, p, s = avaliar("Híbrido: features clássicas + QSVC", "hibrido", pipe_quantico(),
                  F[idx_tr], y1[idx_tr], F[idx_te], y1[idx_te], True)
c1.append(r); preds["Híbrido: features clássicas + QSVC"] = (p, s); r2, p2, s2 = avaliar("Quântico puro: leitura instantânea + QSVC", "quantico", pipe_quantico(False),
                     IN[idx_tr], y1[idx_tr], IN[idx_te], y1[idx_te], True)
c1.append(r2); preds["Quântico puro: leitura instantânea + QSVC"] = (p2, s2)

# classico treinado com o conjunto de treino completo (referencia de teto)
print("  -- referencia: classico com conjunto de treino completo --")
for nome, mdl in [("SVM-RBF (clássico, treino completo)", SVC(kernel="rbf", random_state=SEED)),
                  ("Random Forest (clássico, treino completo)", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
                  ("Rede Neural MLP (clássico, treino completo)", MLPClassifier(hidden_layer_sizes=(64,32), max_iter=800, random_state=SEED))]:
    r, _, _ = avaliar(nome, "classico_completo", pipe_classico(mdl),
                      F[idx_tr_all], y1[idx_tr_all], F[idx_te], y1[idx_te], True)
    c1.append(r)
resultados["cenario1"] = c1

print("\n=== CENARIO 2 - predicao de manutencao ===")
c2 = []
for nome, mdl in [("Random Forest (clássico)", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
                  ("Gradient Boosting (clássico)", GradientBoostingClassifier(random_state=SEED)),
                  ("Rede Neural MLP (clássico)", MLPClassifier(hidden_layer_sizes=(64,32), max_iter=800, random_state=SEED))]:
    r, p, _ = avaliar(nome, "classico", pipe_classico(mdl), F[idx_tr], y2[idx_tr], F[idx_te], y2[idx_te], False)
    c2.append(r); preds["c2:"+nome] = (p, None)
r, p, _ = avaliar("Híbrido: features clássicas + QSVC", "hibrido", pipe_quantico(),
                  F[idx_tr], y2[idx_tr], F[idx_te], y2[idx_te], False)
c2.append(r); preds["c2:Híbrido: features clássicas + QSVC"] = (p, None)
r2, p2, _ = avaliar("Quântico puro: leitura instantânea + QSVC", "quantico", pipe_quantico(False),
                    IN[idx_tr], y2[idx_tr], IN[idx_te], y2[idx_te], False)
c2.append(r2); preds["c2:Quântico puro: leitura instantânea + QSVC"] = (p2, None)
print("  -- referencia: classico com conjunto de treino completo --")
for nome, mdl in [("Random Forest (clássico, treino completo)", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
                  ("Gradient Boosting (clássico, treino completo)", GradientBoostingClassifier(random_state=SEED)),
                  ("Rede Neural MLP (clássico, treino completo)", MLPClassifier(hidden_layer_sizes=(64,32), max_iter=800, random_state=SEED))]:
    r, _, _ = avaliar(nome, "classico_completo", pipe_classico(mdl),
                      F[idx_tr_all], y2[idx_tr_all], F[idx_te], y2[idx_te], False)
    c2.append(r)
resultados["cenario2"] = c2

# ---------------------------------------------------------------------------
# Robustez: desempenho em amostras adversariais e por faixa de SNR
# ---------------------------------------------------------------------------
print("\n=== Robustez (cenario 1): amostras adversariais e SNR ===")
TRES1 = ["Random Forest (clássico)", "Híbrido: features clássicas + QSVC",
         "Quântico puro: leitura instantânea + QSVC"]
rob = []
yte1 = y1[idx_te]
m_adv = adv_te == 1
m_anom_visivel = (yte1 == 1) & (adv_te == 0)
m_snr_baixo = snr_te <= 17.0
m_snr_alto = snr_te >= 23.0
for nome in TRES1:
    p, s = preds[nome]
    rob.append({"modelo": nome,
                "recall_anomalias_visiveis": float(recall_score(yte1[m_anom_visivel], p[m_anom_visivel],
                                                                zero_division=0, labels=[1], average="macro")),
                "recall_anomalias_adversariais": float((p[m_adv] == 1).mean()) if m_adv.sum() else float("nan"),
                "n_adversariais": int(m_adv.sum()),
                "f1_snr_baixo(<=17dB)": float(f1_score(yte1[m_snr_baixo], p[m_snr_baixo], zero_division=0)),
                "f1_snr_alto(>=23dB)": float(f1_score(yte1[m_snr_alto], p[m_snr_alto], zero_division=0)),
                "auc_snr_baixo": float(roc_auc_score(yte1[m_snr_baixo], s[m_snr_baixo])),
                "auc_snr_alto": float(roc_auc_score(yte1[m_snr_alto], s[m_snr_alto]))})
    print(f"  {nome:52s} recall_adv={rob[-1]['recall_anomalias_adversariais']:.4f} "
          f"recall_visivel={rob[-1]['recall_anomalias_visiveis']:.4f} "
          f"AUC(SNR baixo)={rob[-1]['auc_snr_baixo']:.4f} AUC(SNR alto)={rob[-1]['auc_snr_alto']:.4f}")
resultados["robustez_cenario1"] = rob

# ---------------------------------------------------------------------------
# FIGURAS
# ---------------------------------------------------------------------------
CORES = {"classico": "#2A6EBB", "hibrido": "#2E7D32", "quantico": "#C2185B"}

# (1) curvas ROC sobrepostas - cenario 1
plt.figure(figsize=(6.8, 5.4))
for r in c1:
    if r["familia"] == "classico_completo": continue
    nome = r["modelo"]; p, s = preds[nome]
    fpr, tpr, _ = roc_curve(yte1, s)
    plt.plot(fpr, tpr, lw=1.9, color=CORES[r["familia"]],
             ls={"classico":"-","hibrido":"-","quantico":"--"}[r["familia"]],
             alpha=0.9 if r["familia"] != "classico" else 0.55,
             label=f"{nome} - AUC={r['auc_roc']:.4f}")
plt.plot([0,1],[0,1],":",color="#999",lw=1.1,label="Aleatório (AUC=0.5)")
plt.xlabel("Taxa de falsos positivos"); plt.ylabel("Taxa de verdadeiros positivos")
plt.title("Cenário 1 - Curvas ROC sobrepostas (clássico x híbrido x quântico puro)\n"
          f"FORZY Sprint 2 | treino={len(idx_tr)} | teste={len(idx_te)} janelas", fontsize=10)
plt.legend(loc="lower right", fontsize=7.2); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIG,"s2_roc_cenario1.png"), dpi=160); plt.close()

# (2) barras agrupadas F1 e AUC por modelo e cenario
fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.6))
for ax, tabela, titulo in [(axes[0], [r for r in c1 if r["familia"] != "classico_completo"], "Cenário 1 - Detecção de anomalias"),
                           (axes[1], [r for r in c2 if r["familia"] != "classico_completo"], "Cenário 2 - Predição de manutenção")]:
    x = np.arange(len(tabela)); w = 0.38
    ax.bar(x-w/2, [r["f1_macro"] for r in tabela], w, label="F1-score macro", color="#455A64")
    ax.bar(x+w/2, [r["auc_roc"] for r in tabela], w, label="AUC-ROC", color="#FF8F00")
    for i, r in enumerate(tabela):
        ax.text(i-w/2, r["f1_macro"]+0.012, f"{r['f1_macro']:.3f}", ha="center", fontsize=7)
        ax.text(i+w/2, r["auc_roc"]+0.012, f"{r['auc_roc']:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([r["modelo"].replace(" (clássico)","").replace("Híbrido: features clássicas + ","Híbrido ").replace("Quântico puro: leitura instantânea + ","Quântico ") for r in tabela],
                                         rotation=20, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1.13); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8); ax.set_title(titulo, fontsize=10.5)
fig.suptitle("Benchmark Sprint 2 - F1-score macro e AUC-ROC por modelo e cenário", fontsize=11.5)
plt.tight_layout(rect=[0,0,1,0.93]); plt.savefig(os.path.join(FIG,"s2_barras_f1_auc.png"), dpi=160); plt.close()

# (3) heatmap de 6 matrizes de confusao (3 modelos x 2 cenarios)
def plot_cm(ax, cm, classes, titulo, cmap):
    cm = np.array(cm); cmn = cm/np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8, rotation=90, va="center")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i,j]:.2f}\n(n={cm[i,j]})", ha="center", va="center",
                    fontsize=7, color="white" if cmn[i,j] > 0.55 else "black")
    ax.set_xlabel("Predito", fontsize=8); ax.set_ylabel("Real", fontsize=8)
    ax.set_title(titulo, fontsize=8.8)

sel1 = [r for r in c1 if r["modelo"] in TRES1]
TRES2 = ["Random Forest (clássico)", "Híbrido: features clássicas + QSVC",
         "Quântico puro: leitura instantânea + QSVC"]
sel2 = [r for r in c2 if r["modelo"] in TRES2]
fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.0))
rot = {"Random Forest (clássico)": "Clássico (Random Forest)",
       "Híbrido: features clássicas + QSVC": "Híbrido (features + QSVC)",
       "Quântico puro: leitura instantânea + QSVC": "Quântico puro (QSVC)"}
for j, r in enumerate(sel1):
    plot_cm(axes[0, j], r["matriz_confusao"], ["normal","anomalia"],
            f"Cen.1 - {rot[r['modelo']]}\nF1={r['f1']:.3f} | AUC={r['auc_roc']:.3f}",
            {"classico":"Blues","hibrido":"Greens","quantico":"RdPu"}[r["familia"]])
for j, r in enumerate(sel2):
    plot_cm(axes[1, j], r["matriz_confusao"], CLASSES,
            f"Cen.2 - {rot[r['modelo']]}\nF1 macro={r['f1_macro']:.3f}",
            {"classico":"Blues","hibrido":"Greens","quantico":"RdPu"}[r["familia"]])
fig.suptitle("Matrizes de confusão normalizadas - 3 modelos x 2 cenários (Sprint 2)", fontsize=12)
plt.tight_layout(rect=[0,0,1,0.95]); plt.savefig(os.path.join(FIG,"s2_matrizes_confusao.png"), dpi=160); plt.close()

# (4) dispersao tempo de treino x AUC
fig, ax = plt.subplots(figsize=(7.6, 5.0))
for r in c1:
    if r["familia"] == "classico_completo": continue
    ax.scatter(max(r["tempo_treino_s"], 1e-2), r["auc_roc"], s=110, color=CORES[r["familia"]],
               edgecolor="k", zorder=3)
    ax.annotate(r["modelo"].replace(" (clássico)","").replace("Híbrido: features clássicas + ","Hib. ").replace("Quântico puro: leitura instantânea + ","Qtc. "),
                (max(r["tempo_treino_s"],1e-2), r["auc_roc"]), fontsize=7.5,
                xytext=(6,4), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Tempo de treinamento (s) - escala log"); ax.set_ylabel("AUC-ROC")
ax.grid(alpha=0.3, which="both")
ax.set_title("Custo-benefício: tempo de treinamento x AUC-ROC (Cenário 1)", fontsize=10.5)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0],[0],marker="o",color="w",markerfacecolor=v,markersize=9,label=k)
                   for k,v in CORES.items()], fontsize=8.5, loc="lower left")
plt.tight_layout(); plt.savefig(os.path.join(FIG,"s2_custo_beneficio.png"), dpi=160); plt.close()

# (5) robustez adversarial
fig, ax = plt.subplots(figsize=(8.4, 4.4))
x = np.arange(len(rob)); w = 0.26
ax.bar(x-w, [r["recall_anomalias_visiveis"] for r in rob], w, label="Recall - anomalias visíveis", color="#2E7D32")
ax.bar(x,   [r["recall_anomalias_adversariais"] for r in rob], w, label="Recall - anomalias adversariais", color="#D32F2F")
ax.bar(x+w, [r["auc_snr_baixo"] for r in rob], w, label="AUC - janelas com SNR <= 17 dB", color="#1565C0")
ax.set_xticks(x); ax.set_xticklabels([rot[r["modelo"]] for r in rob], fontsize=8)
ax.set_ylim(0,1.1); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
ax.set_title("Robustez a ruído e a dados adversariais - Cenário 1", fontsize=10.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"s2_robustez.png"), dpi=160); plt.close()

# ---------------------------------------------------------------------------
json.dump(resultados, open(os.path.join(RES,"resultados_benchmark_sprint2.json"),"w",encoding="utf-8"),
          indent=2, ensure_ascii=False)
cols = ["modelo","familia","acuracia","precisao_macro","recall_macro","f1_macro","auc_roc",
        "tempo_treino_s","tempo_inferencia_ms_amostra"]
pd.DataFrame(c1)[cols].round(4).to_csv(os.path.join(RES,"tabela_cenario1_sprint2.csv"), index=False)
pd.DataFrame(c2)[cols].round(4).to_csv(os.path.join(RES,"tabela_cenario2_sprint2.csv"), index=False)
pd.DataFrame(rob).round(4).to_csv(os.path.join(RES,"tabela_robustez_sprint2.csv"), index=False)
print("\n", pd.DataFrame(c1)[cols].round(4).to_string(index=False))
print("\n", pd.DataFrame(c2)[cols].round(4).to_string(index=False))
print("\nOK -> results/resultados_benchmark_sprint2.json")
