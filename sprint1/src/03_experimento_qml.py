# -*- coding: utf-8 -*-
"""
FORZY / Sprint 1 - Experimento principal: QML x baseline classico.

  Cenario 1 - Deteccao de anomalias  : QSVC (ZZFeatureMap / PauliFeatureMap) x SVM-RBF
  Cenario 2 - Predicao de manutencao : VQC (RealAmplitudes + COBYLA)         x Random Forest

Configuracao de codificacao herdada de 02_estudo_codificacao.py.
Simulacao: Qiskit statevector (FidelityStatevectorKernel / StatevectorSampler).
Semente 42 em todas as etapas.
"""
import os, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)

from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap, RealAmplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals

SEED = 42; np.random.seed(SEED); algorithm_globals.random_seed = SEED
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES, FIG = (os.path.join(BASE, d) for d in ("data", "results", "figures"))
for d in (RES, FIG): os.makedirs(d, exist_ok=True)

N_QUBITS, N_TREINO, VQC_MAXITER, VQC_MAXITER_LC = 4, 200, 300, 200
SHOTS = 1024
CORES = {"classico": "#2A6EBB", "quantico": "#C2185B", "pauli": "#7B1FA2"}
FAIXAS = {"[0, pi/4]": (0, np.pi/4), "[0, pi/2]": (0, np.pi/2), "[0, pi]": (0, np.pi),
          "[-pi/2, pi/2]": (-np.pi/2, np.pi/2), "[-pi, pi]": (-np.pi, np.pi)}

est = json.load(open(os.path.join(RES, "estudo_codificacao.json"), encoding="utf-8"))
CFG_Q = est["melhor_qsvc"]; CFG_V = est["melhor_vqc"]
LO1, HI1 = FAIXAS[CFG_Q["escala"]]
LO2, HI2 = FAIXAS[CFG_V["escala"]]
REPS1, ENT1 = int(CFG_Q["reps"]), CFG_Q["entanglement"]
print(f"Config QSVC herdada: escala={CFG_Q['escala']} reps={REPS1} ent={ENT1}")
print(f"Config VQC  herdada: escala={CFG_V['escala']}")

# ---------------------------------------------------------------------------
df = pd.read_csv(os.path.join(DATA, "forzy_motor_sprint1.csv"), parse_dates=["timestamp"])
FEATS = ["tensao_V", "corrente_A", "temperatura_C", "rotacao_RPM", "vibracao_mm_s"]
X_raw = df[FEATS].values
y1 = df["label_anomalia"].values
le = LabelEncoder().fit(["normal", "alerta", "critico"])
CLASSES = list(le.classes_)
y2 = le.transform(df["classe_manutencao"].values)

def preparar(X, y, lo, hi):
    Xp, Xte, yp, yte = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    Xtr, _, ytr, _ = train_test_split(Xp, yp, train_size=N_TREINO, random_state=SEED, stratify=yp)
    pre = Pipeline([("std", StandardScaler()),
                    ("pca", PCA(n_components=N_QUBITS, random_state=SEED)),
                    ("ang", MinMaxScaler(feature_range=(lo, hi)))])
    return pre.fit_transform(Xtr), np.clip(pre.transform(Xte), lo, hi), ytr, yte, pre

Xtr1, Xte1, ytr1, yte1, pre1 = preparar(X_raw, y1, LO1, HI1)
Xtr2, Xte2, ytr2, yte2, pre2 = preparar(X_raw, y2, LO2, HI2)
evr = pre1.named_steps["pca"].explained_variance_ratio_
print(f"Cen.1 treino={Xtr1.shape} teste={Xte1.shape} anomalias_treino={int(ytr1.sum())}")
print(f"Cen.2 treino={Xtr2.shape} teste={Xte2.shape} dist_treino={np.bincount(ytr2).tolist()} (ordem {CLASSES})")
print(f"PCA variancia explicada: {evr.round(4).tolist()} -> total {evr.sum():.4f}")

R = {"config": {"seed": SEED, "n_qubits": N_QUBITS, "n_treino": N_TREINO,
                "n_teste": int(len(yte1)), "shots": SHOTS,
                "vqc_maxiter": VQC_MAXITER, "vqc_maxiter_curva": VQC_MAXITER_LC,
                "escala_cen1": CFG_Q["escala"], "zz_reps_cen1": REPS1, "entanglement_cen1": ENT1,
                "escala_cen2": CFG_V["escala"],
                "pca_variancia_explicada": [float(v) for v in evr],
                "pca_variancia_total": float(evr.sum()),
                "classes_cen2": CLASSES,
                "dist_treino_cen2": np.bincount(ytr2).tolist(),
                "dist_teste_cen2": np.bincount(yte2).tolist(),
                "dist_treino_cen1": np.bincount(ytr1).tolist(),
                "dist_teste_cen1": np.bincount(yte1).tolist()}}

def met_bin(nome, yt, yp, ys, ttr, tinf):
    return {"modelo": nome, "acuracia": float(accuracy_score(yt, yp)),
            "precisao": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "auc_roc": float(roc_auc_score(yt, ys)),
            "matriz_confusao": confusion_matrix(yt, yp).tolist(),
            "tempo_treino_s": round(ttr, 4),
            "tempo_inferencia_ms_amostra": round(1000*tinf/len(yt), 4)}

def met_multi(nome, yt, yp, ttr, tinf):
    rep = classification_report(yt, yp, target_names=CLASSES, output_dict=True, zero_division=0)
    return {"modelo": nome, "acuracia": float(accuracy_score(yt, yp)),
            "precisao_macro": float(precision_score(yt, yp, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(yt, yp, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "f1_ponderado": float(f1_score(yt, yp, average="weighted", zero_division=0)),
            "por_classe": {c: {k: float(v) for k, v in rep[c].items()} for c in CLASSES},
            "matriz_confusao": confusion_matrix(yt, yp).tolist(),
            "tempo_treino_s": round(ttr, 4),
            "tempo_inferencia_ms_amostra": round(1000*tinf/len(yt), 4)}

# ======================= CENARIO 1 ==========================================
print("\n=== CENARIO 1: deteccao de anomalias ===", flush=True)
t0 = time.time(); svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED).fit(Xtr1, ytr1)
t_svm = time.time()-t0
t0 = time.time(); p_svm = svm.predict(Xte1); ti_svm = time.time()-t0
m_svm = met_bin("SVM-RBF (classico)", yte1, p_svm, svm.decision_function(Xte1), t_svm, ti_svm)
print(f"SVM-RBF   acc={m_svm['acuracia']:.4f} f1={m_svm['f1']:.4f} auc={m_svm['auc_roc']:.4f} t={t_svm:.3f}s")

fm_zz = ZZFeatureMap(N_QUBITS, reps=REPS1, entanglement=ENT1)
t0 = time.time()
qsvc = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=fm_zz), C=1.0, random_state=SEED).fit(Xtr1, ytr1)
t_q = time.time()-t0
t0 = time.time(); p_q = qsvc.predict(Xte1); ti_q = time.time()-t0
s_q = qsvc.decision_function(Xte1)
m_qsvc = met_bin(f"QSVC ZZFeatureMap reps={REPS1} (quantico)", yte1, p_q, s_q, t_q, ti_q)
print(f"QSVC-ZZ   acc={m_qsvc['acuracia']:.4f} f1={m_qsvc['f1']:.4f} auc={m_qsvc['auc_roc']:.4f} t={t_q:.3f}s")

fm_pauli = PauliFeatureMap(N_QUBITS, reps=REPS1, paulis=["Z", "ZZ", "ZZZ"], entanglement=ENT1)
t0 = time.time()
qsvcp = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=fm_pauli), C=1.0, random_state=SEED).fit(Xtr1, ytr1)
t_qp = time.time()-t0
t0 = time.time(); p_qp = qsvcp.predict(Xte1); ti_qp = time.time()-t0
s_qp = qsvcp.decision_function(Xte1)
m_qsvcp = met_bin("QSVC PauliFeatureMap Z,ZZ,ZZZ (quantico)", yte1, p_qp, s_qp, t_qp, ti_qp)
print(f"QSVC-Pauli acc={m_qsvcp['acuracia']:.4f} f1={m_qsvcp['f1']:.4f} auc={m_qsvcp['auc_roc']:.4f} t={t_qp:.3f}s")

R["cenario1"] = {"classico": m_svm, "quantico": m_qsvc, "quantico_pauli": m_qsvcp}

plt.figure(figsize=(6.6, 5.2))
for sc, m, cor, ls in [(svm.decision_function(Xte1), m_svm, CORES["classico"], "-"),
                       (s_q, m_qsvc, CORES["quantico"], "-"),
                       (s_qp, m_qsvcp, CORES["pauli"], "--")]:
    fpr, tpr, _ = roc_curve(yte1, sc)
    plt.plot(fpr, tpr, ls, color=cor, lw=2, label=f"{m['modelo']} - AUC={m['auc_roc']:.4f}")
plt.plot([0,1],[0,1], ":", color="#999", lw=1.2, label="Classificador aleatório (AUC=0.5)")
plt.xlabel("Taxa de falsos positivos (FPR)"); plt.ylabel("Taxa de verdadeiros positivos (TPR)")
plt.title(f"Cenário 1 - Curva ROC: clássico x quântico\nFORZY | treino={N_TREINO} | teste={len(yte1)} | {N_QUBITS} qubits")
plt.legend(loc="lower right", fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_roc_cenario1.png"), dpi=160); plt.close()

# ======================= CENARIO 2 ==========================================
print("\n=== CENARIO 2: predicao de manutencao ===", flush=True)
t0 = time.time()
rf = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced").fit(Xtr2, ytr2)
t_rf = time.time()-t0
t0 = time.time(); p_rf = rf.predict(Xte2); ti_rf = time.time()-t0
m_rf = met_multi("Random Forest (classico)", yte2, p_rf, t_rf, ti_rf)
print(f"RF   acc={m_rf['acuracia']:.4f} f1_macro={m_rf['f1_macro']:.4f} t={t_rf:.3f}s")

hist = []
t0 = time.time()
vqc = VQC(feature_map=ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear"),
          ansatz=RealAmplitudes(N_QUBITS, reps=2),
          optimizer=COBYLA(maxiter=VQC_MAXITER),
          sampler=StatevectorSampler(default_shots=SHOTS, seed=SEED),
          interpret=lambda x: x % 3, output_shape=3,
          callback=lambda w, l: hist.append(float(l)))
vqc.fit(Xtr2, ytr2); t_vqc = time.time()-t0
t0 = time.time(); p_vqc = np.asarray(vqc.predict(Xte2)); ti_vqc = time.time()-t0
m_vqc = met_multi("VQC RealAmplitudes reps=2 (quantico)", yte2, p_vqc, t_vqc, ti_vqc)
print(f"VQC  acc={m_vqc['acuracia']:.4f} f1_macro={m_vqc['f1_macro']:.4f} t={t_vqc:.1f}s")

R["cenario2"] = {"classico": m_rf, "quantico": m_vqc,
                 "vqc_historico_perda": hist,
                 "vqc_n_parametros": int(vqc.ansatz.num_parameters),
                 "vqc_n_iteracoes": len(hist)}

plt.figure(figsize=(6.6, 4.0))
plt.plot(hist, color=CORES["quantico"], lw=1.4)
plt.xlabel("Avaliação da função objetivo (COBYLA)"); plt.ylabel("Perda (cross-entropy)")
plt.title(f"Cenário 2 - Convergência do VQC\nRealAmplitudes(reps=2), {N_QUBITS} qubits, {vqc.ansatz.num_parameters} parâmetros")
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_convergencia_vqc.png"), dpi=160); plt.close()

def plot_cm(ax, cm, classes, titulo, cmap):
    cm = np.array(cm); cmn = cm/np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8, rotation=90, va="center")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i,j]:.2f}\n(n={cm[i,j]})", ha="center", va="center",
                    fontsize=7.5, color="white" if cmn[i,j] > 0.55 else "black")
    ax.set_xlabel("Predito"); ax.set_ylabel("Real"); ax.set_title(titulo, fontsize=9)

fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.4))
plot_cm(axes[0,0], m_svm["matriz_confusao"], ["normal","anomalia"], "Cen.1 - SVM-RBF (clássico)", "Blues")
plot_cm(axes[0,1], m_qsvc["matriz_confusao"], ["normal","anomalia"], "Cen.1 - QSVC (quântico)", "RdPu")
plot_cm(axes[1,0], m_rf["matriz_confusao"], CLASSES, "Cen.2 - Random Forest (clássico)", "Blues")
plot_cm(axes[1,1], m_vqc["matriz_confusao"], CLASSES, "Cen.2 - VQC (quântico)", "RdPu")
fig.suptitle("Matrizes de confusão normalizadas - Sprint 1 (FORZY)", fontsize=11)
plt.tight_layout(rect=[0,0,1,0.95])
plt.savefig(os.path.join(FIG, "s1_matrizes_confusao.png"), dpi=160); plt.close()

# ======================= CURVAS DE APRENDIZADO ==============================
print("\n=== Curvas de aprendizado ===", flush=True)
TAM = [40, 80, 120, 160, 200]
lc = {"tamanhos": TAM, **{k: [] for k in
      ["cen1_classico","cen1_quantico","cen2_classico","cen2_quantico",
       "cen1_t_classico","cen1_t_quantico","cen2_t_classico","cen2_t_quantico"]}}

def sub(X, y, n):
    if n >= len(y): return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, random_state=SEED, stratify=y)
    return Xs, ys

for n in TAM:
    Xs, ys = sub(Xtr1, ytr1, n)
    t0 = time.time(); m = SVC(kernel="rbf", random_state=SEED).fit(Xs, ys); lc["cen1_t_classico"].append(round(time.time()-t0,4))
    lc["cen1_classico"].append(float(f1_score(yte1, m.predict(Xte1), zero_division=0)))
    t0 = time.time()
    q = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=ZZFeatureMap(N_QUBITS, reps=REPS1, entanglement=ENT1)),
             C=1.0, random_state=SEED).fit(Xs, ys)
    lc["cen1_t_quantico"].append(round(time.time()-t0,4))
    lc["cen1_quantico"].append(float(f1_score(yte1, q.predict(Xte1), zero_division=0)))
    print(f"  cen1 n={n:3d}  F1 classico={lc['cen1_classico'][-1]:.4f}  F1 quantico={lc['cen1_quantico'][-1]:.4f}", flush=True)

for n in TAM:
    Xs, ys = sub(Xtr2, ytr2, n)
    t0 = time.time()
    m = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced").fit(Xs, ys)
    lc["cen2_t_classico"].append(round(time.time()-t0,4))
    lc["cen2_classico"].append(float(f1_score(yte2, m.predict(Xte2), average="macro", zero_division=0)))
    t0 = time.time()
    v = VQC(feature_map=ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear"),
            ansatz=RealAmplitudes(N_QUBITS, reps=2), optimizer=COBYLA(maxiter=VQC_MAXITER_LC),
            sampler=StatevectorSampler(default_shots=SHOTS, seed=SEED),
            interpret=lambda x: x % 3, output_shape=3)
    v.fit(Xs, ys); lc["cen2_t_quantico"].append(round(time.time()-t0,2))
    lc["cen2_quantico"].append(float(f1_score(yte2, np.asarray(v.predict(Xte2)), average="macro", zero_division=0)))
    print(f"  cen2 n={n:3d}  F1m classico={lc['cen2_classico'][-1]:.4f}  F1m quantico={lc['cen2_quantico'][-1]:.4f} ({lc['cen2_t_quantico'][-1]:.0f}s)", flush=True)

R["curva_aprendizado"] = lc

fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
axes[0].plot(TAM, lc["cen1_classico"], "o-", color=CORES["classico"], label="SVM-RBF (clássico)")
axes[0].plot(TAM, lc["cen1_quantico"], "s-", color=CORES["quantico"], label="QSVC (quântico)")
axes[0].set_title("Cenário 1 - Detecção de anomalias"); axes[0].set_ylabel("F1-score (conjunto de teste)")
axes[1].plot(TAM, lc["cen2_classico"], "o-", color=CORES["classico"], label="Random Forest (clássico)")
axes[1].plot(TAM, lc["cen2_quantico"], "s-", color=CORES["quantico"], label="VQC (quântico)")
axes[1].set_title("Cenário 2 - Predição de manutenção"); axes[1].set_ylabel("F1-score macro (conjunto de teste)")
for ax in axes: ax.set_xlabel("Amostras de treinamento"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5); ax.set_ylim(0,1.02)
fig.suptitle("Curvas de aprendizado - Sprint 1 (FORZY)", fontsize=11)
plt.tight_layout(rect=[0,0,1,0.93])
plt.savefig(os.path.join(FIG, "s1_curvas_aprendizado.png"), dpi=160); plt.close()

plt.figure(figsize=(6.8, 4.2))
plt.plot(TAM, lc["cen1_t_classico"], "o-", color=CORES["classico"], label="SVM-RBF (cen.1)")
plt.plot(TAM, lc["cen1_t_quantico"], "s-", color=CORES["quantico"], label="QSVC (cen.1)")
plt.plot(TAM, lc["cen2_t_classico"], "o--", color="#5C9BD5", label="Random Forest (cen.2)")
plt.plot(TAM, lc["cen2_t_quantico"], "s--", color="#E91E63", label="VQC (cen.2)")
plt.yscale("log"); plt.xlabel("Amostras de treinamento"); plt.ylabel("Tempo de treinamento (s) - escala log")
plt.title("Custo computacional do treinamento - Sprint 1")
plt.grid(alpha=0.3, which="both"); plt.legend(fontsize=8.5); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_custo_computacional.png"), dpi=160); plt.close()

def info_circ(qc, nome):
    d = qc.decompose().decompose()
    return {"nome": nome, "n_qubits": int(qc.num_qubits), "profundidade": int(d.depth()),
            "n_portas": int(sum(d.count_ops().values())), "n_parametros": int(qc.num_parameters)}
R["circuitos"] = [info_circ(fm_zz, f"ZZFeatureMap(reps={REPS1}, {ENT1})"),
                  info_circ(fm_pauli, f"PauliFeatureMap(Z,ZZ,ZZZ, reps={REPS1})"),
                  info_circ(ZZFeatureMap(N_QUBITS, reps=2, entanglement='linear'), "ZZFeatureMap(reps=2, linear) - VQC"),
                  info_circ(RealAmplitudes(N_QUBITS, reps=2), "RealAmplitudes(reps=2)")]

json.dump(R, open(os.path.join(RES, "resultados_sprint1.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)

t1 = pd.DataFrame([{"Cenario":"1 - Anomalias","Modelo":m["modelo"],"Acuracia":m["acuracia"],
                    "Precisao":m["precisao"],"Recall":m["recall"],"F1":m["f1"],"AUC-ROC":m["auc_roc"],
                    "Treino (s)":m["tempo_treino_s"],"Inferencia (ms/am.)":m["tempo_inferencia_ms_amostra"]}
                   for m in (m_svm, m_qsvc, m_qsvcp)])
t2 = pd.DataFrame([{"Cenario":"2 - Manutencao","Modelo":m["modelo"],"Acuracia":m["acuracia"],
                    "Precisao macro":m["precisao_macro"],"Recall macro":m["recall_macro"],
                    "F1 macro":m["f1_macro"],"F1 ponderado":m["f1_ponderado"],
                    "Treino (s)":m["tempo_treino_s"],"Inferencia (ms/am.)":m["tempo_inferencia_ms_amostra"]}
                   for m in (m_rf, m_vqc)])
t1.round(4).to_csv(os.path.join(RES, "tabela_cenario1_sprint1.csv"), index=False)
t2.round(4).to_csv(os.path.join(RES, "tabela_cenario2_sprint1.csv"), index=False)
print("\n", t1.round(4).to_string(index=False))
print("\n", t2.round(4).to_string(index=False))
print("\nOK -> results/resultados_sprint1.json")
