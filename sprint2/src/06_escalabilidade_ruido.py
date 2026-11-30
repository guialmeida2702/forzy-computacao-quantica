# -*- coding: utf-8 -*-
"""
FORZY / Sprint 2 - Escalabilidade, robustez a ruido e efeito NISQ.

(1) Curva de escalabilidade 200 -> 5.000+ amostras (classico x hibrido).
(2) Validacao cruzada por grupo (GroupKFold nos 8 ciclos) para os classicos.
(3) Degradacao sob injecao controlada de ruido no conjunto de teste.
(4) Efeito NISQ no kernel quantico: numero finito de shots + despolarizacao
    global (K_ruidoso = (1-p) K_ideal + p/2^n), modelo padrao para fidelity
    kernels executados em hardware ruidoso.
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import roc_auc_score, f1_score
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
N_QUBITS = 4

cal = json.load(open(os.path.join(RES,"calibracao_quantica.json"), encoding="utf-8"))
LO, HI = cal["faixa_adotada"]["lo"], cal["faixa_adotada"]["hi"]
def fmap(): return ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear")

INFO = json.load(open(os.path.join(RES,"info_features.json"), encoding="utf-8"))
JANELA = int(INFO["janela_min"])
F  = np.load(os.path.join(DATA,"janelas_brutas.npy")).astype(float)
y1 = np.load(os.path.join(DATA,"y_cenario1.npy"))
from sklearn.preprocessing import LabelEncoder as _LE
y2 = _LE().fit(["normal","alerta","critico"]).transform(
        np.load(os.path.join(DATA,"y_cenario2.npy"), allow_pickle=True))
meta = pd.read_csv(os.path.join(DATA,"metadados_janelas.csv"))
m_te = (meta["conjunto"] == "teste").values
ciclos = meta["ciclo"].values
idx_tr_all = np.where(~m_te)[0]; idx_te = np.where(m_te)[0]
Fte, yte = F[idx_te], y1[idx_te]
R = {}

def pipe_cls(m):
    return ImbPipeline([("extrator", ExtratorFeaturesClassicas(janela=JANELA)),
                        ("std", StandardScaler()),
                        ("smote", SMOTE(random_state=SEED)), ("clf", m)])

def pipe_qtc():
    return ImbPipeline([("extrator", ExtratorFeaturesClassicas(janela=JANELA)),
                        ("std", StandardScaler()),
                        ("pca", PCA(N_QUBITS, random_state=SEED)),
                        ("smote", SMOTE(random_state=SEED)),
                        ("ang", MinMaxScaler((LO, HI))),
                        ("qsvc", QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=fmap()),
                                      C=1.0, random_state=SEED))])

# ---------------------------------------------------------------------------
# (1) Escalabilidade
# ---------------------------------------------------------------------------
print("=== (1) Escalabilidade 200 -> conjunto completo ===")
TAM = [200, 500, 1000, 2000, len(idx_tr_all)]
esc = []
for n in TAM:
    if n >= len(idx_tr_all):
        sub = idx_tr_all
    else:
        sub, _ = train_test_split(idx_tr_all, train_size=n, random_state=SEED, stratify=y1[idx_tr_all])
    linha = {"n_treino": int(len(sub))}
    for nome, pipe in [("SVM-RBF", pipe_cls(SVC(kernel="rbf", random_state=SEED))),
                       ("RandomForest", pipe_cls(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))),
                       ("MLP", pipe_cls(MLPClassifier(hidden_layer_sizes=(64,32), max_iter=800, random_state=SEED))),
                       ("Hibrido_QSVC", pipe_qtc())]:
        t0 = time.time(); pipe.fit(F[sub], y1[sub]); t = time.time()-t0
        s = pipe.decision_function(Fte) if hasattr(pipe, "decision_function") else pipe.predict_proba(Fte)[:,1]
        linha[f"{nome}_AUC"] = float(roc_auc_score(yte, s))
        linha[f"{nome}_F1"] = float(f1_score(yte, pipe.predict(Fte), zero_division=0))
        linha[f"{nome}_tempo_s"] = round(t, 2)
    esc.append(linha)
    print("  ", {k: (round(v,4) if isinstance(v,float) else v) for k,v in linha.items()}, flush=True)
R["escalabilidade"] = esc
tab_esc = pd.DataFrame(esc); tab_esc.round(4).to_csv(os.path.join(RES,"escalabilidade.csv"), index=False)

# --- ponto de 5.000+ amostras: treino nos ciclos 1-7, teste no ciclo 8 ------
# O ciclo 8 concentra 1.896 das 5.888 janelas; deixa-lo de fora limitaria o treino a
# 3.992 amostras. Para atingir o ponto de >5.000 exigido pelo enunciado mantendo o
# protocolo de hold-out por ciclo, usa-se como teste o ciclo 5 - que contem o regime
# de anomalia multivariada, garantindo positivos no conjunto de avaliacao.
CICLO_HOLDOUT = 5
print(f"\n=== (1b) Ponto de >5.000 amostras (treino: todos os ciclos exceto {CICLO_HOLDOUT}; "
      f"teste: ciclo {CICLO_HOLDOUT}) ===")
tr8 = np.where(ciclos != CICLO_HOLDOUT)[0]; te8 = np.where(ciclos == CICLO_HOLDOUT)[0]
p5 = {"n_treino": int(len(tr8)), "n_teste": int(len(te8)), "ciclo_holdout": int(CICLO_HOLDOUT)}
for nome, pipe in [("SVM-RBF", pipe_cls(SVC(kernel="rbf", random_state=SEED))),
                   ("RandomForest", pipe_cls(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))),
                   ("MLP", pipe_cls(MLPClassifier(hidden_layer_sizes=(64,32), max_iter=800, random_state=SEED))),
                   ("Hibrido_QSVC", pipe_qtc())]:
    t0 = time.time(); pipe.fit(F[tr8], y1[tr8]); t = time.time()-t0
    s = pipe.decision_function(F[te8]) if hasattr(pipe,"decision_function") else pipe.predict_proba(F[te8])[:,1]
    p5[f"{nome}_AUC"] = float(roc_auc_score(y1[te8], s))
    p5[f"{nome}_F1"] = float(f1_score(y1[te8], pipe.predict(F[te8]), zero_division=0))
    p5[f"{nome}_tempo_s"] = round(t, 2)
    print(f"   {nome:14s} AUC={p5[f'{nome}_AUC']:.4f} F1={p5[f'{nome}_F1']:.4f} t={t:.1f}s", flush=True)
R["ponto_5000"] = p5

# ---------------------------------------------------------------------------
# (1c) Escalabilidade no Cenario 2 (predicao de manutencao)
# ---------------------------------------------------------------------------
print("\n=== (1c) Escalabilidade no Cenario 2 ===")
TAM2 = [200, 500, 1000, 2000, len(idx_tr_all)]
esc2 = []
for n in TAM2:
    if n >= len(idx_tr_all):
        sub = idx_tr_all
    else:
        sub, _ = train_test_split(idx_tr_all, train_size=n, random_state=SEED, stratify=y2[idx_tr_all])
    linha = {"n_treino": int(len(sub))}
    for nome, pipe in [("RandomForest", pipe_cls(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))),
                       ("MLP", pipe_cls(MLPClassifier(hidden_layer_sizes=(64,32), max_iter=800, random_state=SEED)))]:
        t0 = time.time(); pipe.fit(F[sub], y2[sub]); t = time.time()-t0
        linha[f"{nome}_F1m"] = float(f1_score(y2[idx_te], pipe.predict(F[idx_te]), average="macro", zero_division=0))
        linha[f"{nome}_tempo_s"] = round(t, 2)
    if len(sub) <= 2000:      # o QSVC multiclasse fica proibitivo acima disso
        t0 = time.time(); pq = pipe_qtc(); pq.fit(F[sub], y2[sub]); t = time.time()-t0
        linha["Hibrido_QSVC_F1m"] = float(f1_score(y2[idx_te], pq.predict(F[idx_te]), average="macro", zero_division=0))
        linha["Hibrido_QSVC_tempo_s"] = round(t, 2)
    else:
        linha["Hibrido_QSVC_F1m"] = None; linha["Hibrido_QSVC_tempo_s"] = None
    esc2.append(linha)
    print("  ", {k: (round(v,4) if isinstance(v,float) else v) for k,v in linha.items()}, flush=True)
R["escalabilidade_cenario2"] = esc2
pd.DataFrame(esc2).round(4).to_csv(os.path.join(RES,"escalabilidade_cenario2.csv"), index=False)

# ---------------------------------------------------------------------------
# (2) GroupKFold por ciclo (modelos classicos)
# ---------------------------------------------------------------------------
print("\n=== (2) GroupKFold por ciclo (8 folds, ~5.150 amostras de treino por fold) ===")
gkf = GroupKFold(n_splits=8); cv = []
for nome, mk in [("SVM-RBF", lambda: SVC(kernel="rbf", random_state=SEED)),
                 ("RandomForest", lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
                 ("MLP", lambda: MLPClassifier(hidden_layer_sizes=(64,32), max_iter=800, random_state=SEED))]:
    aucs, f1s, ns = [], [], []
    for tr, te in gkf.split(F, y1, groups=ciclos):
        if len(np.unique(y1[te])) < 2: continue
        p = pipe_cls(mk()).fit(F[tr], y1[tr])
        aucs.append(roc_auc_score(y1[te], p.decision_function(F[te]) if hasattr(p,"decision_function") else p.predict_proba(F[te])[:,1]))
        f1s.append(f1_score(y1[te], p.predict(F[te]), zero_division=0)); ns.append(len(tr))
    cv.append({"modelo": nome, "n_folds": len(aucs), "n_treino_medio": int(np.mean(ns)),
               "AUC_media": float(np.mean(aucs)), "AUC_desvio": float(np.std(aucs)),
               "F1_media": float(np.mean(f1s)), "F1_desvio": float(np.std(f1s))})
    print(f"   {nome:14s} AUC={cv[-1]['AUC_media']:.4f}+/-{cv[-1]['AUC_desvio']:.4f} "
          f"F1={cv[-1]['F1_media']:.4f}+/-{cv[-1]['F1_desvio']:.4f} (n_treino~{cv[-1]['n_treino_medio']})", flush=True)
R["groupkfold_classico"] = cv

# ---------------------------------------------------------------------------
# (3) Degradacao sob injecao de ruido no conjunto de teste
# ---------------------------------------------------------------------------
print("\n=== (3) Injecao de ruido no conjunto de teste ===")
idx_q, _ = train_test_split(idx_tr_all, train_size=1000, random_state=SEED, stratify=y1[idx_tr_all])
modelos_rob = {"Clássico (Random Forest)": pipe_cls(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)).fit(F[idx_q], y1[idx_q]),
               "Clássico (SVM-RBF)": pipe_cls(SVC(kernel="rbf", random_state=SEED)).fit(F[idx_q], y1[idx_q]),
               "Híbrido (features + QSVC)": pipe_qtc().fit(F[idx_q], y1[idx_q])}
sigma_ref = F[idx_tr_all].std(axis=0)
NIVEIS = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
rng = np.random.default_rng(SEED)
deg = []
for nivel in NIVEIS:
    Fn = Fte + rng.normal(0, nivel*sigma_ref, Fte.shape)
    linha = {"nivel_ruido_sigma": nivel}
    for nome, m in modelos_rob.items():
        s = m.decision_function(Fn) if hasattr(m,"decision_function") else m.predict_proba(Fn)[:,1]
        linha[nome] = float(roc_auc_score(yte, s))
    deg.append(linha); print("  ", {k: (round(v,4) if isinstance(v,float) else v) for k,v in linha.items()}, flush=True)
R["degradacao_ruido"] = deg

# ---------------------------------------------------------------------------
# (4) Efeito NISQ: shots finitos + despolarizacao global
# ---------------------------------------------------------------------------
print("\n=== (4) Efeito NISQ no kernel quantico ===")
# reproduz manualmente as etapas do pipeline hibrido ate a matriz de kernel
ext = ExtratorFeaturesClassicas(janela=JANELA)
Fq = ext.transform(F[idx_q]); Fte_ext = ext.transform(Fte)
std = StandardScaler().fit(Fq); pca = PCA(N_QUBITS, random_state=SEED).fit(std.transform(Fq))
Ztr = pca.transform(std.transform(Fq))
Ztr, ytr_q = SMOTE(random_state=SEED).fit_resample(Ztr, y1[idx_q])
ang = MinMaxScaler((LO, HI)).fit(Ztr)
A = ang.transform(Ztr); B = np.clip(ang.transform(pca.transform(std.transform(Fte_ext))), LO, HI)

qk = FidelityStatevectorKernel(feature_map=fmap())
t0 = time.time(); K_tr = qk.evaluate(A); K_te = qk.evaluate(B, A)
print(f"   kernel ideal calculado ({A.shape[0]}x{A.shape[0]}) em {time.time()-t0:.1f}s", flush=True)

def aplicar_nisq(K, shots, p_dep, rng):
    """Despolarizacao global + ruido de amostragem binomial dos shots."""
    d = 2 ** N_QUBITS
    Kn = (1 - p_dep) * K + p_dep / d
    if shots is not None:
        Kn = rng.binomial(shots, np.clip(Kn, 0, 1)) / shots
    return Kn

SHOTS = [128, 512, 2048, 8192, None]
P_DEP = [0.0, 0.02, 0.05, 0.10, 0.20]
nisq = []
for p_dep in P_DEP:
    for shots in SHOTS:
        r = np.random.default_rng(SEED)
        Ktr_n = aplicar_nisq(K_tr, shots, p_dep, r)
        Ktr_n = (Ktr_n + Ktr_n.T) / 2
        Kte_n = aplicar_nisq(K_te, shots, p_dep, r)
        clf = SVC(kernel="precomputed", C=1.0, random_state=SEED).fit(Ktr_n, ytr_q)
        auc = roc_auc_score(yte, clf.decision_function(Kte_n))
        f1 = f1_score(yte, clf.predict(Kte_n), zero_division=0)
        nisq.append({"p_despolarizacao": p_dep, "shots": (shots if shots else "exato (statevector)"),
                     "AUC": float(auc), "F1": float(f1)})
    print(f"   p_dep={p_dep:.2f}: " + "  ".join(f"{n['shots']}->AUC {n['AUC']:.4f}" for n in nisq[-len(SHOTS):]), flush=True)
R["nisq"] = nisq
pd.DataFrame(nisq).round(4).to_csv(os.path.join(RES,"efeito_nisq.csv"), index=False)

# ---------------------------------------------------------------------------
# FIGURAS
# ---------------------------------------------------------------------------
tab_esc2 = pd.DataFrame(esc2)
fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.4))
for nome, cor, mk in [("SVM-RBF","#2A6EBB","o"),("RandomForest","#0097A7","^"),
                      ("MLP","#7B1FA2","v"),("Hibrido_QSVC","#2E7D32","s")]:
    axes[0].plot(tab_esc["n_treino"], tab_esc[f"{nome}_AUC"], mk+"-", color=cor, label=nome)
    axes[2].plot(tab_esc["n_treino"], tab_esc[f"{nome}_tempo_s"], mk+"-", color=cor, label=nome)
for nome, cor, mk in [("RandomForest","#0097A7","^"),("MLP","#7B1FA2","v"),("Hibrido_QSVC","#2E7D32","s")]:
    col = f"{nome}_F1m"
    if col in tab_esc2:
        m = tab_esc2[col].notna()
        axes[1].plot(tab_esc2.loc[m,"n_treino"], tab_esc2.loc[m,col], mk+"-", color=cor, label=nome)
axes[0].set_ylabel("AUC-ROC (teste: ciclos 7-8)"); axes[0].set_ylim(0.75, 1.01)
axes[0].set_title("Cenário 1 — detecção de anomalias", fontsize=10)
axes[1].set_ylabel("F1-score macro (teste: ciclos 7-8)"); axes[1].set_ylim(0.4, 1.0)
axes[1].set_title("Cenário 2 — predição de manutenção", fontsize=10)
axes[2].set_ylabel("Tempo de treinamento (s) - escala log"); axes[2].set_yscale("log")
axes[2].set_title("Custo de treinamento (Cenário 1)", fontsize=10)
for ax in axes:
    ax.set_xlabel("Amostras de treinamento"); ax.set_xscale("log"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
fig.suptitle("Curvas de aprendizado e custo em função do volume de dados", fontsize=11.5)
plt.tight_layout(rect=[0,0,1,0.93]); plt.savefig(os.path.join(FIG,"s2_escalabilidade.png"), dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(7.4, 4.4))
tabd = pd.DataFrame(deg)
for nome, cor in [("Clássico (Random Forest)","#2A6EBB"),("Clássico (SVM-RBF)","#0097A7"),
                  ("Híbrido (features + QSVC)","#2E7D32")]:
    ax.plot(tabd["nivel_ruido_sigma"], tabd[nome], "o-", color=cor, label=nome)
ax.set_xlabel("Ruído injetado no teste (fração do desvio-padrão de cada canal de sensor)")
ax.set_ylabel("AUC-ROC"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5)
ax.set_title("Degradação sob ruído crescente - clássico x híbrido (Cenário 1)", fontsize=10.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"s2_degradacao_ruido.png"), dpi=160); plt.close()

piv = pd.DataFrame(nisq).pivot(index="p_despolarizacao", columns="shots", values="AUC")
piv = piv[[c for c in [128,512,2048,8192,"exato (statevector)"] if c in piv.columns]]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
lo_, hi_ = float(piv.values.min()), float(piv.values.max())
marg = max((hi_-lo_)*0.15, 1e-4)
im = ax.imshow(piv.values, cmap="RdYlGn", vmin=lo_-marg, vmax=hi_+marg, aspect="auto")
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([str(c) for c in piv.columns], fontsize=8.5)
ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([f"p = {v:.2f}" for v in piv.index], fontsize=8.5)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i,j]:.4f}".replace(".", ","), ha="center", va="center", fontsize=8.5)
ax.set_xlabel("Número de shots por avaliação do kernel"); ax.set_ylabel("Taxa de despolarização global")
ax.set_title("Impacto do ruído NISQ no QSVC híbrido - AUC-ROC (Cenário 1)", fontsize=10.5)
plt.colorbar(im, ax=ax, label="AUC-ROC"); plt.tight_layout()
plt.savefig(os.path.join(FIG,"s2_ruido_nisq.png"), dpi=160); plt.close()

json.dump(R, open(os.path.join(RES,"escalabilidade_ruido.json"),"w",encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nOK -> results/escalabilidade_ruido.json")
