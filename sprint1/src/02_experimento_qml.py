# -*- coding: utf-8 -*-
"""
FORZY / Digital Twin - Sprint 1
Prova de conceito: QML x baseline classico em dois cenarios.

  Cenario 1 - Deteccao de anomalias  : QSVC (ZZFeatureMap)  x  SVM-RBF
  Cenario 2 - Predicao de manutencao : VQC (RealAmplitudes) x  Random Forest

Simulacao quantica: Qiskit (statevector) via FidelityStatevectorKernel e
Sampler primitive. Semente fixa 42 em todas as etapas.
"""
import os, json, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix,
                             classification_report)

from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap, RealAmplitudes
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals

SEED = 42
np.random.seed(SEED)
algorithm_globals.random_seed = SEED

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data"); RES = os.path.join(BASE, "results"); FIG = os.path.join(BASE, "figures")
for d in (RES, FIG): os.makedirs(d, exist_ok=True)

N_QUBITS   = 4      # = n_components do PCA
N_TREINO   = 200    # limite da POC (custo da simulacao quantica)
VQC_MAXITER = 150

CORES = {"classico": "#2A6EBB", "quantico": "#C2185B", "hibrido": "#2E7D32"}

# ---------------------------------------------------------------------------
# Pre-processamento
# ---------------------------------------------------------------------------
df = pd.read_csv(os.path.join(DATA, "forzy_motor_sprint1.csv"), parse_dates=["timestamp"])
FEATS = ["tensao_V", "corrente_A", "temperatura_C", "rotacao_RPM", "vibracao_mm_s"]
X_raw = df[FEATS].values
y1 = df["label_anomalia"].values
le = LabelEncoder().fit(["normal", "alerta", "critico"])
y2 = le.transform(df["classe_manutencao"].values)

def preparar(X, y, n_treino=N_TREINO, test_size=0.30):
    """StandardScaler -> PCA(4) -> MinMaxScaler[-pi, pi]; treino limitado a n_treino."""
    Xtr_pool, Xte, ytr_pool, yte = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y)
    Xtr, _, ytr, _ = train_test_split(
        Xtr_pool, ytr_pool, train_size=n_treino, random_state=SEED, stratify=ytr_pool)
    pre = Pipeline([("std", StandardScaler()),
                    ("pca", PCA(n_components=N_QUBITS, random_state=SEED)),
                    ("ang", MinMaxScaler(feature_range=(-np.pi, np.pi)))])
    Xtr_p = pre.fit_transform(Xtr)
    Xte_p = np.clip(pre.transform(Xte), -np.pi, np.pi)
    return Xtr_p, Xte_p, ytr, yte, pre

Xtr1, Xte1, ytr1, yte1, pre1 = preparar(X_raw, y1)
Xtr2, Xte2, ytr2, yte2, pre2 = preparar(X_raw, y2)

print(f"Cenario 1  treino={Xtr1.shape}  teste={Xte1.shape}  anomalias treino={ytr1.sum()}")
print(f"Cenario 2  treino={Xtr2.shape}  teste={Xte2.shape}  dist treino={np.bincount(ytr2)}")
print(f"Variancia explicada PCA (cen.1): {pre1.named_steps['pca'].explained_variance_ratio_.round(4)} "
      f"= {pre1.named_steps['pca'].explained_variance_ratio_.sum():.4f}")

resultados = {"config": {
    "seed": SEED, "n_qubits": N_QUBITS, "n_treino": N_TREINO,
    "n_teste_cen1": int(len(yte1)), "n_teste_cen2": int(len(yte2)),
    "vqc_maxiter": VQC_MAXITER,
    "pca_variancia_explicada": [float(v) for v in pre1.named_steps['pca'].explained_variance_ratio_],
    "pca_variancia_total": float(pre1.named_steps['pca'].explained_variance_ratio_.sum()),
}}

# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------
def metricas_bin(nome, y_true, y_pred, y_score, t_treino, t_infer):
    return {
        "modelo": nome,
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "precisao": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_score)),
        "matriz_confusao": confusion_matrix(y_true, y_pred).tolist(),
        "tempo_treino_s": round(t_treino, 3),
        "tempo_inferencia_ms_amostra": round(1000 * t_infer / len(y_true), 4),
    }

def metricas_multi(nome, y_true, y_pred, t_treino, t_infer, classes):
    rep = classification_report(y_true, y_pred, target_names=classes,
                                output_dict=True, zero_division=0)
    return {
        "modelo": nome,
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "precisao_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_ponderado": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "por_classe": {c: {k: float(v) for k, v in rep[c].items()} for c in classes},
        "matriz_confusao": confusion_matrix(y_true, y_pred).tolist(),
        "tempo_treino_s": round(t_treino, 3),
        "tempo_inferencia_ms_amostra": round(1000 * t_infer / len(y_true), 4),
    }

# ===========================================================================
# CENARIO 1 - DETECCAO DE ANOMALIAS
# ===========================================================================
print("\n=== CENARIO 1: deteccao de anomalias ===")

# --- baseline classico: SVM-RBF -------------------------------------------
t0 = time.time(); svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED)
svm.fit(Xtr1, ytr1); t_svm = time.time() - t0
t0 = time.time(); p_svm = svm.predict(Xte1); ti_svm = time.time() - t0
s_svm = svm.decision_function(Xte1)
m_svm = metricas_bin("SVM-RBF (classico)", yte1, p_svm, s_svm, t_svm, ti_svm)
print(f"SVM-RBF  acc={m_svm['acuracia']:.4f}  f1={m_svm['f1']:.4f}  auc={m_svm['auc_roc']:.4f}  t={t_svm:.2f}s")

# --- QSVC com ZZFeatureMap -------------------------------------------------
fm_zz = ZZFeatureMap(feature_dimension=N_QUBITS, reps=2, entanglement="linear")
t0 = time.time()
k_zz = FidelityStatevectorKernel(feature_map=fm_zz)
qsvc = QSVC(quantum_kernel=k_zz, C=1.0, random_state=SEED)
qsvc.fit(Xtr1, ytr1); t_qsvc = time.time() - t0
t0 = time.time(); p_qsvc = qsvc.predict(Xte1); ti_qsvc = time.time() - t0
s_qsvc = qsvc.decision_function(Xte1)
m_qsvc = metricas_bin("QSVC ZZFeatureMap (quantico)", yte1, p_qsvc, s_qsvc, t_qsvc, ti_qsvc)
print(f"QSVC-ZZ  acc={m_qsvc['acuracia']:.4f}  f1={m_qsvc['f1']:.4f}  auc={m_qsvc['auc_roc']:.4f}  t={t_qsvc:.2f}s")

# --- QSVC com PauliFeatureMap (ablacao) ------------------------------------
fm_pauli = PauliFeatureMap(feature_dimension=N_QUBITS, reps=2,
                           paulis=["Z", "ZZ", "ZZZ"], entanglement="linear")
t0 = time.time()
k_p = FidelityStatevectorKernel(feature_map=fm_pauli)
qsvc_p = QSVC(quantum_kernel=k_p, C=1.0, random_state=SEED)
qsvc_p.fit(Xtr1, ytr1); t_qsvcp = time.time() - t0
t0 = time.time(); p_qsvcp = qsvc_p.predict(Xte1); ti_qsvcp = time.time() - t0
s_qsvcp = qsvc_p.decision_function(Xte1)
m_qsvcp = metricas_bin("QSVC PauliFeatureMap (quantico)", yte1, p_qsvcp, s_qsvcp, t_qsvcp, ti_qsvcp)
print(f"QSVC-Pau acc={m_qsvcp['acuracia']:.4f}  f1={m_qsvcp['f1']:.4f}  auc={m_qsvcp['auc_roc']:.4f}  t={t_qsvcp:.2f}s")

resultados["cenario1"] = {"classico": m_svm, "quantico": m_qsvc, "quantico_pauli": m_qsvcp}

# --- curva ROC -------------------------------------------------------------
plt.figure(figsize=(6.4, 5.2))
for score, nome, cor, ls in [(s_svm, m_svm["modelo"], CORES["classico"], "-"),
                             (s_qsvc, m_qsvc["modelo"], CORES["quantico"], "-"),
                             (s_qsvcp, m_qsvcp["modelo"], "#7B1FA2", "--")]:
    fpr, tpr, _ = roc_curve(yte1, score)
    plt.plot(fpr, tpr, ls, color=cor, lw=2,
             label=f"{nome} (AUC={roc_auc_score(yte1, score):.3f})")
plt.plot([0, 1], [0, 1], ":", color="#999999", lw=1.2, label="Aleatorio (AUC=0.500)")
plt.xlabel("Taxa de falsos positivos (FPR)"); plt.ylabel("Taxa de verdadeiros positivos (TPR)")
plt.title("Cenario 1 - Curva ROC: classico x quantico\n(FORZY, treino = 200 amostras, 4 qubits)")
plt.legend(loc="lower right", fontsize=8.5); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_roc_cenario1.png"), dpi=160); plt.close()

# ===========================================================================
# CENARIO 2 - PREDICAO DE MANUTENCAO
# ===========================================================================
print("\n=== CENARIO 2: predicao de manutencao ===")
CLASSES = list(le.classes_)   # ordem alfabetica: alerta, critico, normal

t0 = time.time()
rf = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced")
rf.fit(Xtr2, ytr2); t_rf = time.time() - t0
t0 = time.time(); p_rf = rf.predict(Xte2); ti_rf = time.time() - t0
m_rf = metricas_multi("Random Forest (classico)", yte2, p_rf, t_rf, ti_rf, CLASSES)
print(f"RF   acc={m_rf['acuracia']:.4f}  f1_macro={m_rf['f1_macro']:.4f}  t={t_rf:.2f}s")

hist = []
def cb(_w, loss): hist.append(float(loss))
t0 = time.time()
vqc = VQC(feature_map=ZZFeatureMap(feature_dimension=N_QUBITS, reps=2, entanglement="linear"),
          ansatz=RealAmplitudes(num_qubits=N_QUBITS, reps=2),
          optimizer=COBYLA(maxiter=VQC_MAXITER), callback=cb)
vqc.fit(Xtr2, ytr2); t_vqc = time.time() - t0
t0 = time.time(); p_vqc = vqc.predict(Xte2); ti_vqc = time.time() - t0
p_vqc = np.asarray(p_vqc)
if p_vqc.ndim > 1: p_vqc = p_vqc.argmax(axis=1)
m_vqc = metricas_multi("VQC RealAmplitudes (quantico)", yte2, p_vqc, t_vqc, ti_vqc, CLASSES)
print(f"VQC  acc={m_vqc['acuracia']:.4f}  f1_macro={m_vqc['f1_macro']:.4f}  t={t_vqc:.2f}s")

resultados["cenario2"] = {"classico": m_rf, "quantico": m_vqc,
                          "vqc_historico_perda": hist,
                          "vqc_n_parametros": int(vqc.ansatz.num_parameters)}

# --- convergencia do VQC ---------------------------------------------------
plt.figure(figsize=(6.4, 4.0))
plt.plot(hist, color=CORES["quantico"], lw=1.6)
plt.xlabel("Iteracao do COBYLA"); plt.ylabel("Perda (cross-entropy)")
plt.title("Cenario 2 - Convergencia do VQC (RealAmplitudes reps=2, 4 qubits)")
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_convergencia_vqc.png"), dpi=160); plt.close()

# --- matrizes de confusao --------------------------------------------------
def plot_cm(ax, cm, classes, titulo, cmap):
    cmn = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i,j]:.2f}\n({cm[i,j]})", ha="center", va="center",
                    fontsize=7.5, color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xlabel("Predito"); ax.set_ylabel("Real"); ax.set_title(titulo, fontsize=9)
    return im

fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2))
plot_cm(axes[0,0], np.array(m_svm["matriz_confusao"]), ["normal","anomalia"],
        "Cen.1 - SVM-RBF (classico)", "Blues")
plot_cm(axes[0,1], np.array(m_qsvc["matriz_confusao"]), ["normal","anomalia"],
        "Cen.1 - QSVC ZZFeatureMap (quantico)", "RdPu")
plot_cm(axes[1,0], np.array(m_rf["matriz_confusao"]), CLASSES,
        "Cen.2 - Random Forest (classico)", "Blues")
plot_cm(axes[1,1], np.array(m_vqc["matriz_confusao"]), CLASSES,
        "Cen.2 - VQC (quantico)", "RdPu")
fig.suptitle("Matrizes de confusao normalizadas - Sprint 1 (FORZY)", fontsize=11)
plt.tight_layout(rect=[0,0,1,0.96])
plt.savefig(os.path.join(FIG, "s1_matrizes_confusao.png"), dpi=160); plt.close()

# ===========================================================================
# CURVAS DE APRENDIZADO
# ===========================================================================
print("\n=== Curvas de aprendizado ===")
TAMANHOS = [40, 80, 120, 160, 200]

def subamostra(X, y, n):
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, random_state=SEED, stratify=y)
    return Xs, ys

lc = {"tamanhos": TAMANHOS, "cen1_classico": [], "cen1_quantico": [],
      "cen2_classico": [], "cen2_quantico": [],
      "cen1_tempo_classico": [], "cen1_tempo_quantico": [],
      "cen2_tempo_classico": [], "cen2_tempo_quantico": []}

for n in TAMANHOS:
    Xs, ys = subamostra(Xtr1, ytr1, n)
    t0 = time.time(); m = SVC(kernel="rbf", random_state=SEED).fit(Xs, ys); tc = time.time()-t0
    lc["cen1_classico"].append(float(f1_score(yte1, m.predict(Xte1), zero_division=0)))
    lc["cen1_tempo_classico"].append(round(tc, 3))
    t0 = time.time()
    q = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=fm_zz), C=1.0, random_state=SEED).fit(Xs, ys)
    tq = time.time()-t0
    lc["cen1_quantico"].append(float(f1_score(yte1, q.predict(Xte1), zero_division=0)))
    lc["cen1_tempo_quantico"].append(round(tq, 3))
    print(f"  cen1 n={n:3d}  F1 classico={lc['cen1_classico'][-1]:.4f}  F1 quantico={lc['cen1_quantico'][-1]:.4f}")

for n in TAMANHOS:
    Xs, ys = subamostra(Xtr2, ytr2, n)
    t0 = time.time()
    m = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced").fit(Xs, ys)
    tc = time.time()-t0
    lc["cen2_classico"].append(float(f1_score(yte2, m.predict(Xte2), average="macro", zero_division=0)))
    lc["cen2_tempo_classico"].append(round(tc, 3))
    t0 = time.time()
    v = VQC(feature_map=ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear"),
            ansatz=RealAmplitudes(N_QUBITS, reps=2), optimizer=COBYLA(maxiter=VQC_MAXITER))
    v.fit(Xs, ys); tq = time.time()-t0
    pv = np.asarray(v.predict(Xte2))
    if pv.ndim > 1: pv = pv.argmax(axis=1)
    lc["cen2_quantico"].append(float(f1_score(yte2, pv, average="macro", zero_division=0)))
    lc["cen2_tempo_quantico"].append(round(tq, 3))
    print(f"  cen2 n={n:3d}  F1m classico={lc['cen2_classico'][-1]:.4f}  F1m quantico={lc['cen2_quantico'][-1]:.4f}  ({tq:.0f}s)")

resultados["curva_aprendizado"] = lc

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
axes[0].plot(TAMANHOS, lc["cen1_classico"], "o-", color=CORES["classico"], label="SVM-RBF (classico)")
axes[0].plot(TAMANHOS, lc["cen1_quantico"], "s-", color=CORES["quantico"], label="QSVC (quantico)")
axes[0].set_title("Cenario 1 - Deteccao de anomalias"); axes[0].set_ylabel("F1-score (teste)")
axes[1].plot(TAMANHOS, lc["cen2_classico"], "o-", color=CORES["classico"], label="Random Forest (classico)")
axes[1].plot(TAMANHOS, lc["cen2_quantico"], "s-", color=CORES["quantico"], label="VQC (quantico)")
axes[1].set_title("Cenario 2 - Predicao de manutencao"); axes[1].set_ylabel("F1-score macro (teste)")
for ax in axes:
    ax.set_xlabel("Amostras de treinamento"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5)
fig.suptitle("Curvas de aprendizado - Sprint 1 (FORZY)", fontsize=11)
plt.tight_layout(rect=[0,0,1,0.93])
plt.savefig(os.path.join(FIG, "s1_curvas_aprendizado.png"), dpi=160); plt.close()

# --- custo computacional ---------------------------------------------------
plt.figure(figsize=(6.6, 4.2))
plt.plot(TAMANHOS, lc["cen1_tempo_classico"], "o-", color=CORES["classico"], label="SVM-RBF (cen.1)")
plt.plot(TAMANHOS, lc["cen1_tempo_quantico"], "s-", color=CORES["quantico"], label="QSVC (cen.1)")
plt.plot(TAMANHOS, lc["cen2_tempo_classico"], "o--", color="#5C9BD5", label="Random Forest (cen.2)")
plt.plot(TAMANHOS, lc["cen2_tempo_quantico"], "s--", color="#E91E63", label="VQC (cen.2)")
plt.yscale("log"); plt.xlabel("Amostras de treinamento"); plt.ylabel("Tempo de treinamento (s, escala log)")
plt.title("Custo computacional do treinamento - Sprint 1"); plt.grid(alpha=0.3, which="both")
plt.legend(fontsize=8.5); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_custo_computacional.png"), dpi=160); plt.close()

# --- metadados dos circuitos ----------------------------------------------
def info_circuito(qc, nome):
    d = qc.decompose().decompose()
    return {"nome": nome, "n_qubits": qc.num_qubits, "profundidade": int(d.depth()),
            "n_portas": int(sum(d.count_ops().values())),
            "n_parametros": int(qc.num_parameters)}
resultados["circuitos"] = [
    info_circuito(fm_zz, "ZZFeatureMap(reps=2, linear)"),
    info_circuito(fm_pauli, "PauliFeatureMap(Z,ZZ,ZZZ, reps=2)"),
    info_circuito(RealAmplitudes(N_QUBITS, reps=2), "RealAmplitudes(reps=2)"),
]

with open(os.path.join(RES, "resultados_sprint1.json"), "w", encoding="utf-8") as f:
    json.dump(resultados, f, indent=2, ensure_ascii=False)

# --- tabela consolidada ----------------------------------------------------
tab1 = pd.DataFrame([
    {"Cenario": "1 - Anomalias", "Modelo": m["modelo"], "Acuracia": m["acuracia"],
     "Precisao": m["precisao"], "Recall": m["recall"], "F1": m["f1"], "AUC-ROC": m["auc_roc"],
     "Treino (s)": m["tempo_treino_s"], "Inferencia (ms/amostra)": m["tempo_inferencia_ms_amostra"]}
    for m in (m_svm, m_qsvc, m_qsvcp)])
tab2 = pd.DataFrame([
    {"Cenario": "2 - Manutencao", "Modelo": m["modelo"], "Acuracia": m["acuracia"],
     "Precisao(macro)": m["precisao_macro"], "Recall(macro)": m["recall_macro"],
     "F1(macro)": m["f1_macro"], "F1(ponderado)": m["f1_ponderado"],
     "Treino (s)": m["tempo_treino_s"], "Inferencia (ms/amostra)": m["tempo_inferencia_ms_amostra"]}
    for m in (m_rf, m_vqc)])
tab1.round(4).to_csv(os.path.join(RES, "tabela_cenario1_sprint1.csv"), index=False)
tab2.round(4).to_csv(os.path.join(RES, "tabela_cenario2_sprint1.csv"), index=False)
print("\n", tab1.round(4).to_string(index=False))
print("\n", tab2.round(4).to_string(index=False))
print("\nOK - resultados em results/resultados_sprint1.json")
