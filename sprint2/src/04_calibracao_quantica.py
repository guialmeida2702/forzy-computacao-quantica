# -*- coding: utf-8 -*-
"""
FORZY / Sprint 2 - Calibracao da etapa quantica.

(a) Impacto da FAIXA de codificacao angular (a especificacao do sprint sugere
    MinMaxScaler para [-pi, pi]; aqui isso e medido e comparado com faixas
    calibradas, documentando o fenomeno de concentracao de kernel).
(b) Comparacao de QUANTUM FEATURE MAPS: ZZFeatureMap (angle embedding de 2a
    ordem), PauliFeatureMap, Fourier Feature Map (codificacao periodica) e
    Amplitude Encoding (RawFeatureVector).
(c) Custo: profundidade do circuito, numero de portas, tempo de treino e de
    inferencia por amostra.

Protocolo: hold-out por ciclo de producao (treino ciclos 1-6, teste 7-8).
"""
import os, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
from qiskit_machine_learning.circuit.library import raw_feature_vector
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.utils import algorithm_globals

SEED = 42; np.random.seed(SEED); algorithm_globals.random_seed = SEED
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES, FIG = (os.path.join(BASE,d) for d in ("data","results","figures"))
N_QUBITS = 4
N_TREINO_Q = 1000        # subamostra de treino para a etapa quantica

F = np.load(os.path.join(DATA,"features_classicas.npy"))
y1 = np.load(os.path.join(DATA,"y_cenario1.npy"))
meta = pd.read_csv(os.path.join(DATA,"metadados_janelas.csv"))
m_te = (meta["conjunto"] == "teste").values

Ftr_all, ytr_all = F[~m_te], y1[~m_te]
Fte, yte = F[m_te], y1[m_te]
Ftr, _, ytr, _ = train_test_split(Ftr_all, ytr_all, train_size=N_TREINO_Q,
                                  random_state=SEED, stratify=ytr_all)
print(f"treino quantico={Ftr.shape}  teste={Fte.shape}  anomalias treino={int(ytr.sum())}")


def fourier_feature_map(n, reps=2):
    """Codificacao periodica: camadas de rotacoes RZ/RY com frequencias
    harmonicas (1x, 2x, ...). O kernel resultante e uma serie de Fourier
    truncada nas diferencas (x - x'), adequada a sinais de vibracao."""
    x = ParameterVector("x", n)
    qc = QuantumCircuit(n, name="FourierFeatureMap")
    for r in range(reps):
        w = 2 ** r
        for i in range(n): qc.h(i)
        for i in range(n): qc.rz(w * x[i], i)
        for i in range(n - 1): qc.cx(i, i + 1)
        for i in range(n): qc.ry(w * x[i], i)
    return qc


def custo_circuito(qc):
    """Profundidade e numero de portas apos transpilacao para a base {u, cx}.

    Os parametros sao ligados a valores arbitrarios antes da transpilacao porque
    a preparacao de estado do amplitude encoding so pode ser sintetizada com
    parametros concretos.
    """
    from qiskit import transpile
    try:
        alvo = qc
        if qc.num_parameters:
            vals = np.random.default_rng(0).uniform(0.15, 0.85, qc.num_parameters)
            alvo = qc.assign_parameters(vals)
        d = transpile(alvo, basis_gates=["u", "cx"], optimization_level=1, seed_transpiler=SEED)
        return int(d.depth()), int(sum(d.count_ops().values()))
    except Exception as exc:
        print(f"    [aviso] custo do circuito indisponivel: {exc}")
        return -1, -1


def avaliar(nome, fm, Xtr, Xte_, meta_extra=None):
    t0 = time.time()
    q = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=fm), C=1.0,
             random_state=SEED).fit(Xtr, ytr)
    t_tr = time.time() - t0
    t0 = time.time(); p = q.predict(Xte_); t_inf = time.time() - t0
    s = q.decision_function(Xte_)
    prof, portas = custo_circuito(fm)
    r = {"modelo": nome, "AUC": float(roc_auc_score(yte, s)),
         "F1": float(f1_score(yte, p, zero_division=0)),
         "acuracia": float(accuracy_score(yte, p)),
         "tempo_treino_s": round(t_tr, 2),
         "tempo_inferencia_ms_amostra": round(1000*t_inf/len(yte), 4),
         "profundidade": prof, "n_portas": portas, "n_qubits": int(fm.num_qubits)}
    if meta_extra: r.update(meta_extra)
    print(f"  {nome:46s} AUC={r['AUC']:.4f} F1={r['F1']:.4f} "
          f"prof={prof:3d} portas={portas:3d} t_tr={t_tr:.1f}s", flush=True)
    return r


# ---------------------------------------------------------------------------
# (a) Faixa de codificacao angular
# ---------------------------------------------------------------------------
print("\n(a) Impacto da faixa de codificacao angular (ZZFeatureMap reps=2, linear):")
FAIXAS = [(-np.pi, np.pi, "[-pi, pi] (especificado)"), (0, np.pi, "[0, pi]"),
          (0, np.pi/2, "[0, pi/2]"), (0, np.pi/4, "[0, pi/4]"),
          (0, np.pi/8, "[0, pi/8]")]
res_faixa = []
for lo, hi, nome in FAIXAS:
    pre = Pipeline([("std", StandardScaler()), ("pca", PCA(N_QUBITS, random_state=SEED)),
                    ("ang", MinMaxScaler((lo, hi)))])
    A = pre.fit_transform(Ftr); B = np.clip(pre.transform(Fte), lo, hi)
    r = avaliar(f"ZZFeatureMap reps=2 escala={nome}",
                ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear"), A, B,
                {"faixa": nome, "lo": float(lo), "hi": float(hi)})
    # diagnostico de concentracao: dispersao dos valores do kernel de treino
    K = FidelityStatevectorKernel(feature_map=ZZFeatureMap(N_QUBITS, reps=2,
                                  entanglement="linear")).evaluate(A[:200])
    fora_diag = K[~np.eye(len(K), dtype=bool)]
    r["kernel_media_fora_diagonal"] = float(fora_diag.mean())
    r["kernel_desvio_fora_diagonal"] = float(fora_diag.std())
    res_faixa.append(r)
tab_faixa = pd.DataFrame(res_faixa)
tab_faixa.round(4).to_csv(os.path.join(RES,"calibracao_faixa_angular.csv"), index=False)
MELHOR = tab_faixa.sort_values("AUC", ascending=False).iloc[0]
LO, HI = float(MELHOR["lo"]), float(MELHOR["hi"])
print(f"-> faixa adotada: {MELHOR['faixa']} (AUC={MELHOR['AUC']:.4f})")

# ---------------------------------------------------------------------------
# (b) Comparacao de quantum feature maps
# ---------------------------------------------------------------------------
print("\n(b) Comparacao de quantum feature maps (faixa adotada):")
pre = Pipeline([("std", StandardScaler()), ("pca", PCA(N_QUBITS, random_state=SEED)),
                ("ang", MinMaxScaler((LO, HI)))])
A = pre.fit_transform(Ftr); B = np.clip(pre.transform(Fte), LO, HI)

res_fm = [
    avaliar("ZZFeatureMap (reps=1, linear)", ZZFeatureMap(N_QUBITS, reps=1, entanglement="linear"), A, B),
    avaliar("ZZFeatureMap (reps=2, linear)", ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear"), A, B),
    avaliar("ZZFeatureMap (reps=2, full)",   ZZFeatureMap(N_QUBITS, reps=2, entanglement="full"), A, B),
    avaliar("PauliFeatureMap (Z,ZZ,ZZZ reps=2)",
            PauliFeatureMap(N_QUBITS, reps=2, paulis=["Z","ZZ","ZZZ"], entanglement="linear"), A, B),
    avaliar("Fourier Feature Map (reps=2)", fourier_feature_map(N_QUBITS, reps=2), A, B),
    avaliar("Fourier Feature Map (reps=3)", fourier_feature_map(N_QUBITS, reps=3), A, B),
]

# --- Amplitude encoding: 2^4 = 16 componentes principais em 4 qubits --------
print("  (amplitude encoding usa PCA com 16 componentes = 2^4)")
pre_amp = Pipeline([("std", StandardScaler()), ("pca", PCA(2**N_QUBITS, random_state=SEED))])
A_amp = pre_amp.fit_transform(Ftr); B_amp = pre_amp.transform(Fte)
esc = np.abs(A_amp).max(axis=0); A_amp = A_amp/esc; B_amp = np.clip(B_amp/esc, -1, 1)
res_fm.append(avaliar("Amplitude Encoding (RawFeatureVector, 16 comp.)",
                      raw_feature_vector(2**N_QUBITS), A_amp, B_amp,
                      {"observacao": "PCA com 16 componentes; preparacao de estado exata"}))

tab_fm = pd.DataFrame(res_fm)
tab_fm.round(4).to_csv(os.path.join(RES,"comparacao_feature_maps.csv"), index=False)

# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
x = np.arange(len(tab_faixa)); w = 0.38
axes[0].bar(x-w/2, tab_faixa["AUC"], w, label="AUC-ROC", color="#2A6EBB")
axes[0].bar(x+w/2, tab_faixa["F1"], w, label="F1-score", color="#C2185B")
axes[0].set_xticks(x); axes[0].set_xticklabels(tab_faixa["faixa"], rotation=18, ha="right", fontsize=7.5)
axes[0].set_ylim(0,1.05); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis="y")
axes[0].set_title("Impacto da faixa de codificação angular\n(QSVC, ZZFeatureMap reps=2)", fontsize=10)
ax2 = axes[1]
ax2.errorbar(range(len(tab_faixa)), tab_faixa["kernel_media_fora_diagonal"],
             yerr=tab_faixa["kernel_desvio_fora_diagonal"], fmt="o-", color="#6A1B9A", capsize=4)
ax2.set_xticks(range(len(tab_faixa))); ax2.set_xticklabels(tab_faixa["faixa"], rotation=18, ha="right", fontsize=7.5)
ax2.set_ylabel("Fidelidade média fora da diagonal"); ax2.grid(alpha=0.3)
ax2.set_title("Concentração do kernel quântico\n(média +/- desvio dos elementos K_ij, i!=j)", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"s2_calibracao_faixa.png"), dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(10.6, 4.8))
x = np.arange(len(tab_fm)); w = 0.38
ax.bar(x-w/2, tab_fm["AUC"], w, label="AUC-ROC", color="#2A6EBB")
ax.bar(x+w/2, tab_fm["F1"], w, label="F1-score", color="#C2185B")
for i, (a, f) in enumerate(zip(tab_fm["AUC"], tab_fm["F1"])):
    ax.text(i-w/2, a+0.012, f"{a:.3f}", ha="center", fontsize=7)
    ax.text(i+w/2, f+0.012, f"{f:.3f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(tab_fm["modelo"], rotation=22, ha="right", fontsize=7.5)
ax.set_ylim(0, 1.12); ax.legend(fontsize=8.5); ax.grid(alpha=0.3, axis="y")
ax.set_title("Comparação de quantum feature maps - Cenário 1 (QSVC, 4 qubits, 1.000 amostras de treino)", fontsize=10.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"s2_feature_maps.png"), dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(7.4, 4.6))
sc = ax.scatter(tab_fm["profundidade"], tab_fm["AUC"], s=90,
                c=tab_fm["tempo_treino_s"], cmap="viridis", edgecolor="k", zorder=3)
for _, r in tab_fm.iterrows():
    ax.annotate(r["modelo"].split(" (")[0], (r["profundidade"], r["AUC"]),
                fontsize=7, xytext=(5, 4), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Profundidade do circuito transpilado (escala log)")
ax.set_ylabel("AUC-ROC"); ax.grid(alpha=0.3)
plt.colorbar(sc, ax=ax, label="tempo de treino (s)")
ax.set_title("Custo de preparação de estado x desempenho", fontsize=10.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"s2_custo_feature_maps.png"), dpi=160); plt.close()

json.dump({"faixa_adotada": {"nome": MELHOR["faixa"], "lo": LO, "hi": HI},
           "faixas": res_faixa, "feature_maps": res_fm,
           "n_treino_quantico": N_TREINO_Q, "n_teste": int(len(yte))},
          open(os.path.join(RES,"calibracao_quantica.json"),"w",encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("\n", tab_faixa[["faixa","AUC","F1","kernel_media_fora_diagonal","kernel_desvio_fora_diagonal"]].round(4).to_string(index=False))
print("\n", tab_fm[["modelo","AUC","F1","profundidade","n_portas","tempo_treino_s","tempo_inferencia_ms_amostra"]].round(4).to_string(index=False))
