# -*- coding: utf-8 -*-
"""
FORZY / Sprint 1 - Validação do kernel quântico no simulador Qiskit Aer.

O enunciado especifica simulação via Qiskit Aer (statevector_simulator ou
qasm_simulator). O experimento principal (03_experimento_qml.py) usa as
primitivas de vetor de estado do Qiskit — exatas e mais rápidas para 4 qubits.
Este script fecha a especificação executando o MESMO kernel nos dois backends do
Aer e verificando a equivalência:

  (a) AerSimulator(method="statevector")  -> estados exatos, kernel de referência;
  (b) AerSimulator() com shots (qasm)     -> estimativa da fidelidade pelo método
      compute-uncompute: prepara U(x_j)† U(x_i)|0> e mede a probabilidade do
      resultado |0...0>, que é exatamente |<phi(x_i)|phi(x_j)>|^2.

Saídas: results/validacao_aer.json e figures/s1_validacao_aer.png
"""
import os, json, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import ZZFeatureMap
from qiskit_aer import AerSimulator
from qiskit_machine_learning.kernels import FidelityStatevectorKernel

SEED = 42
np.random.seed(SEED)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES, FIG = (os.path.join(BASE, d) for d in ("data", "results", "figures"))

N_QUBITS, N_TREINO = 4, 200
SHOTS = 4096
N_TESTE_QASM = 200        # subconjunto do teste usado no backend com shots

cfg = json.load(open(os.path.join(RES, "resultados_sprint1.json"), encoding="utf-8"))["config"]
FAIXAS = {"[0, pi/4]": (0, np.pi/4), "[0, pi/2]": (0, np.pi/2), "[0, pi]": (0, np.pi),
          "[-pi/2, pi/2]": (-np.pi/2, np.pi/2), "[-pi, pi]": (-np.pi, np.pi)}
LO, HI = FAIXAS[cfg["escala_cen1"]]
REPS, ENT = int(cfg["zz_reps_cen1"]), cfg["entanglement_cen1"]
print(f"Configuração herdada do experimento principal: escala={cfg['escala_cen1']} "
      f"reps={REPS} entanglement={ENT}")

# ---------------------------------------------------------------- dados
df = pd.read_csv(os.path.join(DATA, "forzy_motor_sprint1.csv"))
FEATS = ["tensao_V", "corrente_A", "temperatura_C", "rotacao_RPM", "vibracao_mm_s"]
X, y = df[FEATS].values, df["label_anomalia"].values
Xp, Xte, yp, yte = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
Xtr, _, ytr, _ = train_test_split(Xp, yp, train_size=N_TREINO, random_state=SEED, stratify=yp)
pre = Pipeline([("std", StandardScaler()), ("pca", PCA(N_QUBITS, random_state=SEED)),
                ("ang", MinMaxScaler((LO, HI)))])
A = pre.fit_transform(Xtr)
B = np.clip(pre.transform(Xte), LO, HI)
idx_q, _ = train_test_split(np.arange(len(yte)), train_size=N_TESTE_QASM,
                            random_state=SEED, stratify=yte)
Bq, yq = B[idx_q], yte[idx_q]
print(f"treino={A.shape}  teste completo={B.shape}  subconjunto para o backend qasm={Bq.shape}")

fm = ZZFeatureMap(N_QUBITS, reps=REPS, entanglement=ENT)

# ============================================================ (a) Aer statevector
print("\n(a) AerSimulator(method='statevector') — kernel exato")
sim_sv = AerSimulator(method="statevector")
qc_sv = QuantumCircuit(N_QUBITS)
qc_sv.compose(fm, inplace=True)
qc_sv.save_statevector()
qc_sv = transpile(qc_sv, sim_sv, seed_transpiler=SEED)


def estados(Xs, lote=400):
    saida = []
    for i in range(0, len(Xs), lote):
        bloco = Xs[i:i+lote]
        res = sim_sv.run([qc_sv.assign_parameters(x) for x in bloco]).result()
        saida += [np.asarray(res.data(k)["statevector"]) for k in range(len(bloco))]
    return np.array(saida)


t0 = time.time()
sv_A = estados(A); sv_B = estados(B)
t_sv = time.time() - t0
K_tr_aer = np.abs(sv_A.conj() @ sv_A.T) ** 2
K_te_aer = np.abs(sv_B.conj() @ sv_A.T) ** 2
print(f"    {len(A)+len(B)} estados simulados em {t_sv:.2f} s")

# referência: primitiva de vetor de estado usada no experimento principal
t0 = time.time()
qk = FidelityStatevectorKernel(feature_map=fm)
K_tr_ref = qk.evaluate(A); K_te_ref = qk.evaluate(B, A)
t_ref = time.time() - t0
dif_max = float(np.abs(K_tr_aer - K_tr_ref).max())
corr_sv = float(np.corrcoef(K_tr_aer.ravel(), K_tr_ref.ravel())[0, 1])
print(f"    diferença máxima Aer x primitiva: {dif_max:.2e}  |  correlação: {corr_sv:.8f}")

# ============================================================ (b) Aer qasm (shots)
print(f"\n(b) AerSimulator() com {SHOTS} shots — compute-uncompute")
px = ParameterVector("px", N_QUBITS); py = ParameterVector("py", N_QUBITS)
fmx = fm.assign_parameters(dict(zip(fm.parameters, px)))
fmy = fm.assign_parameters(dict(zip(fm.parameters, py)))
qc_cu = fmx.compose(fmy.inverse())
qc_cu.measure_all()
sim_qasm = AerSimulator(seed_simulator=SEED)
qc_cu = transpile(qc_cu, sim_qasm, seed_transpiler=SEED)
ZERO = "0" * N_QUBITS


def fidelidades(pares, lote=4000):
    """pares: lista de (x, y). Retorna a probabilidade estimada de medir |0...0>."""
    out = np.empty(len(pares))
    for i in range(0, len(pares), lote):
        bloco = pares[i:i+lote]
        circs = [qc_cu.assign_parameters({**dict(zip(px, a)), **dict(zip(py, b))}) for a, b in bloco]
        res = sim_qasm.run(circs, shots=SHOTS).result()
        for k in range(len(bloco)):
            out[i+k] = res.get_counts(k).get(ZERO, 0) / SHOTS
    return out


t0 = time.time()
pares_tr = [(A[i], A[j]) for i in range(len(A)) for j in range(i+1, len(A))]
vals = fidelidades(pares_tr)
K_tr_qasm = np.eye(len(A))
k = 0
for i in range(len(A)):
    for j in range(i+1, len(A)):
        K_tr_qasm[i, j] = K_tr_qasm[j, i] = vals[k]; k += 1
pares_te = [(Bq[i], A[j]) for i in range(len(Bq)) for j in range(len(A))]
K_te_qasm = fidelidades(pares_te).reshape(len(Bq), len(A))
t_qasm = time.time() - t0
n_circ = len(pares_tr) + len(pares_te)
print(f"    {n_circ:,} circuitos executados em {t_qasm:.1f} s "
      f"({n_circ/max(t_qasm,1e-9):.0f} circuitos/s)")

erro_med = float(np.abs(K_tr_qasm - K_tr_ref).mean())
erro_max = float(np.abs(K_tr_qasm - K_tr_ref).max())
teorico = float(np.mean(np.sqrt(np.clip(K_tr_ref*(1-K_tr_ref), 0, None)/SHOTS)))
corr_qasm = float(np.corrcoef(K_tr_qasm.ravel(), K_tr_ref.ravel())[0, 1])
print(f"    erro médio |K_qasm - K_exato| = {erro_med:.5f} (previsto por sqrt(p(1-p)/shots): "
      f"{teorico:.5f})  |  correlação: {corr_qasm:.6f}")

# ============================================================ classificação
def avaliar(Ktr, Kte, yte_, rotulo):
    t0 = time.time()
    clf = SVC(kernel="precomputed", C=1.0, random_state=SEED).fit(Ktr, ytr)
    t = time.time() - t0
    s = clf.decision_function(Kte); p = clf.predict(Kte)
    r = {"backend": rotulo, "acuracia": float(accuracy_score(yte_, p)),
         "f1": float(f1_score(yte_, p, zero_division=0)),
         "auc_roc": float(roc_auc_score(yte_, s)), "tempo_ajuste_svm_s": round(t, 3)}
    print(f"    {rotulo:46s} acc={r['acuracia']:.4f} F1={r['f1']:.4f} AUC={r['auc_roc']:.4f}")
    return r


print("\nDesempenho do QSVC por backend (Cenário 1):")
res = [avaliar(K_tr_ref, K_te_ref, yte, "primitiva de vetor de estado (referência)"),
       avaliar(K_tr_aer, K_te_aer, yte, "Aer statevector_simulator"),
       avaliar(K_tr_qasm, K_te_qasm, yq, f"Aer qasm_simulator ({SHOTS} shots)")]
# mesma métrica no mesmo subconjunto, para comparação pareada com o backend qasm
res.append(avaliar(K_tr_ref, K_te_ref[idx_q], yq,
                   f"referência no subconjunto de {N_TESTE_QASM} amostras"))

saida = {
    "configuracao": {"n_qubits": N_QUBITS, "reps": REPS, "entanglement": ENT,
                     "escala": cfg["escala_cen1"], "n_treino": int(len(A)),
                     "n_teste": int(len(B)), "n_teste_qasm": int(len(Bq)),
                     "shots": SHOTS, "seed": SEED,
                     "versao_aer": __import__("qiskit_aer").__version__},
    "tempos_s": {"aer_statevector": round(t_sv, 3), "primitiva_referencia": round(t_ref, 3),
                 "aer_qasm": round(t_qasm, 1), "n_circuitos_qasm": int(n_circ)},
    "equivalencia_statevector": {"diferenca_maxima": dif_max, "correlacao": corr_sv},
    "efeito_dos_shots": {"erro_medio": erro_med, "erro_maximo": erro_max,
                         "erro_previsto_binomial": teorico, "correlacao": corr_qasm},
    "desempenho": res,
}
json.dump(saida, open(os.path.join(RES, "validacao_aer.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)

# ============================================================ figura
fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))
im0 = axes[0].imshow(K_tr_ref, cmap="viridis", vmin=0, vmax=1)
axes[0].set_title("Kernel exato — primitiva de vetor de estado", fontsize=9.5)
im1 = axes[1].imshow(K_tr_qasm, cmap="viridis", vmin=0, vmax=1)
axes[1].set_title(f"Kernel estimado — Aer qasm, {SHOTS} shots", fontsize=9.5)
for ax, im in ((axes[0], im0), (axes[1], im1)):
    ax.set_xlabel("amostra j"); ax.set_ylabel("amostra i")
    plt.colorbar(im, ax=ax, fraction=0.046)
tri = np.triu_indices(len(A), k=1)
axes[2].scatter(K_tr_ref[tri], K_tr_qasm[tri], s=3, alpha=0.25, color="#C2185B")
axes[2].plot([0, 1], [0, 1], "--", color="#455A64", lw=1.2)
axes[2].set_xlabel("fidelidade exata (Aer statevector)")
axes[2].set_ylabel(f"fidelidade estimada (Aer qasm, {SHOTS} shots)")
axes[2].set_title(f"Correlação = {corr_qasm:.4f} | erro médio = {erro_med:.4f}", fontsize=9.5)
axes[2].grid(alpha=0.3)
fig.suptitle("Validação do kernel quântico no Qiskit Aer — Cenário 1 (200 amostras de treino)",
             fontsize=11.5)
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig(os.path.join(FIG, "s1_validacao_aer.png"), dpi=160)
plt.close()
print("\nOK -> results/validacao_aer.json e figures/s1_validacao_aer.png")
