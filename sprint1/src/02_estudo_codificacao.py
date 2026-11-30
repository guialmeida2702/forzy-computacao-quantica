# -*- coding: utf-8 -*-
"""
FORZY / Sprint 1 - Estudo de sensibilidade da codificacao angular.

Por que este estudo existe: em angle encoding, a faixa de escala aplicada as
componentes do PCA determina o quanto o kernel quantico "satura". Faixas largas
([-pi, pi]) levam a concentracao do kernel (todos os produtos internos tendem ao
mesmo valor) e o classificador degenera. Este script quantifica esse efeito e
fixa a configuracao usada no experimento principal.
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
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals

SEED = 42; algorithm_globals.random_seed = SEED; np.random.seed(SEED)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES, FIG = (os.path.join(BASE, d) for d in ("data", "results", "figures"))
for d in (RES, FIG): os.makedirs(d, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, "forzy_motor_sprint1.csv"))
FEATS = ["tensao_V", "corrente_A", "temperatura_C", "rotacao_RPM", "vibracao_mm_s"]
X = df[FEATS].values
y1 = df["label_anomalia"].values
le = LabelEncoder().fit(["normal", "alerta", "critico"])
y2 = le.transform(df["classe_manutencao"])

def split(y):
    Xp, Xte, yp, yte = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    Xtr, _, ytr, _ = train_test_split(Xp, yp, train_size=200, random_state=SEED, stratify=yp)
    return Xtr, Xte, ytr, yte

ESCALAS = [(0, np.pi/4, "[0, pi/4]"), (0, np.pi/2, "[0, pi/2]"), (0, np.pi, "[0, pi]"),
           (-np.pi/2, np.pi/2, "[-pi/2, pi/2]"), (-np.pi, np.pi, "[-pi, pi]")]

# ---------- A) QSVC: escala x reps x entanglement ---------------------------
Xtr, Xte, ytr, yte = split(y1)
linhas = []
for lo, hi, nome in ESCALAS:
    pre = Pipeline([("s", StandardScaler()), ("p", PCA(4, random_state=SEED)),
                    ("a", MinMaxScaler((lo, hi)))])
    A = pre.fit_transform(Xtr); B = np.clip(pre.transform(Xte), lo, hi)
    for reps in (1, 2):
        for ent in ("linear", "full"):
            t = time.time()
            fm = ZZFeatureMap(4, reps=reps, entanglement=ent)
            q = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=fm),
                     C=1.0, random_state=SEED).fit(A, ytr)
            s = q.decision_function(B); p = q.predict(B)
            linhas.append({"escala": nome, "reps": reps, "entanglement": ent,
                           "AUC": roc_auc_score(yte, s),
                           "F1": f1_score(yte, p, zero_division=0),
                           "acuracia": accuracy_score(yte, p),
                           "tempo_s": round(time.time() - t, 2)})
            print(f"QSVC {nome:15s} reps={reps} {ent:6s} AUC={linhas[-1]['AUC']:.4f} F1={linhas[-1]['F1']:.4f}", flush=True)
tab_q = pd.DataFrame(linhas)
tab_q.round(4).to_csv(os.path.join(RES, "estudo_codificacao_qsvc.csv"), index=False)

piv = tab_q.pivot_table(index="escala", columns=["reps", "entanglement"], values="AUC")
piv = piv.reindex([e[2] for e in ESCALAS])
fig, ax = plt.subplots(figsize=(7.4, 4.2))
im = ax.imshow(piv.values, cmap="RdYlGn", vmin=0.4, vmax=1.0, aspect="auto")
ax.set_xticks(range(piv.shape[1]))
ax.set_xticklabels([f"reps={r}\n{e}" for r, e in piv.columns], fontsize=8)
ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=9)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", fontsize=8.5)
ax.set_title("QSVC - AUC-ROC em função da faixa de codificação angular\n(Cenário 1, 4 qubits, 200 amostras de treino)", fontsize=10)
plt.colorbar(im, ax=ax, label="AUC-ROC"); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_estudo_codificacao_qsvc.png"), dpi=160); plt.close()

# ---------- B) VQC: sensibilidade a escala ---------------------------------
Xtr2, Xte2, ytr2, yte2 = split(y2)
linhas_v = []
for lo, hi, nome in ESCALAS:
    pre = Pipeline([("s", StandardScaler()), ("p", PCA(4, random_state=SEED)),
                    ("a", MinMaxScaler((lo, hi)))])
    A = pre.fit_transform(Xtr2); B = np.clip(pre.transform(Xte2), lo, hi)
    t = time.time()
    v = VQC(feature_map=ZZFeatureMap(4, reps=2, entanglement="linear"),
            ansatz=RealAmplitudes(4, reps=2), optimizer=COBYLA(maxiter=100),
            sampler=StatevectorSampler(default_shots=1024, seed=SEED),
            interpret=lambda x: x % 3, output_shape=3)
    v.fit(A, ytr2); p = np.asarray(v.predict(B))
    linhas_v.append({"escala": nome, "acuracia": accuracy_score(yte2, p),
                     "F1_macro": f1_score(yte2, p, average="macro", zero_division=0),
                     "tempo_s": round(time.time() - t, 1)})
    print(f"VQC  {nome:15s} acc={linhas_v[-1]['acuracia']:.4f} F1m={linhas_v[-1]['F1_macro']:.4f} "
          f"({linhas_v[-1]['tempo_s']}s)", flush=True)
tab_v = pd.DataFrame(linhas_v)
tab_v.round(4).to_csv(os.path.join(RES, "estudo_codificacao_vqc.csv"), index=False)

fig, ax = plt.subplots(figsize=(7.0, 4.0))
x = np.arange(len(tab_v)); w = 0.38
ax.bar(x - w/2, tab_v["acuracia"], w, label="Acurácia", color="#2A6EBB")
ax.bar(x + w/2, tab_v["F1_macro"], w, label="F1-score macro", color="#C2185B")
ax.set_xticks(x); ax.set_xticklabels(tab_v["escala"], fontsize=8.5)
ax.set_ylabel("Desempenho no teste"); ax.set_ylim(0, 1)
ax.set_title("VQC - sensibilidade a faixa de codificação angular\n(Cenário 2, 4 qubits, COBYLA maxiter=100)", fontsize=10)
ax.legend(); ax.grid(alpha=0.3, axis="y"); plt.tight_layout()
plt.savefig(os.path.join(FIG, "s1_estudo_codificacao_vqc.png"), dpi=160); plt.close()

melhor_q = tab_q.sort_values("AUC", ascending=False).iloc[0].to_dict()
melhor_v = tab_v.sort_values("F1_macro", ascending=False).iloc[0].to_dict()
with open(os.path.join(RES, "estudo_codificacao.json"), "w", encoding="utf-8") as f:
    json.dump({"qsvc": linhas, "vqc": linhas_v,
               "melhor_qsvc": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                               for k, v in melhor_q.items()},
               "melhor_vqc": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                              for k, v in melhor_v.items()}}, f, indent=2, ensure_ascii=False)
print("\nMelhor QSVC:", melhor_q)
print("Melhor VQC :", melhor_v)
