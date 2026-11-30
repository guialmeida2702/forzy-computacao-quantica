# -*- coding: utf-8 -*-
"""
FORZY / Sprint 2 -> Sprint 3 - Treino final e exportacao dos modelos.

Gera os artefatos consumidos pelo servico de inferencia do Sprint 3:
  cenario 1 (anomalia)   : QSVC hibrido, QSVC quantico puro, Random Forest classico
  cenario 2 (manutencao) : QSVC hibrido, Random Forest classico, VQC quantico
Todos com probability=True para expor nivel de confianca na API.

Compromisso de implantacao: o QSVC e treinado com um subconjunto de 1.500
janelas. O custo de inferencia do QSVC cresce linearmente com o numero de
vetores de suporte (cada predicao exige uma avaliacao de kernel por vetor de
suporte), de modo que limitar o treino mantem a latencia compativel com o
Digital Twin sem perda relevante de desempenho (ver curva de escalabilidade).
"""
import os, sys, json, time, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals

SEED = 42; np.random.seed(SEED); algorithm_globals.random_seed = SEED
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAIZ = os.path.dirname(BASE)
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)
from forzy_qml.features import ExtratorFeaturesClassicas  # noqa: E402
DATA, RES = os.path.join(BASE,"data"), os.path.join(BASE,"results")
DEST = os.path.abspath(os.path.join(BASE, "..", "sprint3", "modelos"))
os.makedirs(DEST, exist_ok=True)

N_QUBITS, N_DEPLOY, VQC_MAXITER, VQC_TREINO = 4, 1500, 300, 500
cal = json.load(open(os.path.join(RES,"calibracao_quantica.json"), encoding="utf-8"))
LO, HI = cal["faixa_adotada"]["lo"], cal["faixa_adotada"]["hi"]
info_feat = json.load(open(os.path.join(RES,"info_features.json"), encoding="utf-8"))

def fmap(): return ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear")

JANELA = int(info_feat["janela_min"])
# O artefato exportado recebe a JANELA BRUTA e faz a extracao de caracteristicas
# como primeiro passo do proprio Pipeline: nao ha pre-processamento externo ao
# modelo, o que elimina qualquer divergencia entre treino e inferencia.
F  = np.load(os.path.join(DATA,"janelas_brutas.npy")).astype(float)
IN = np.load(os.path.join(DATA,"leituras_instantaneas.npy"))
y1 = np.load(os.path.join(DATA,"y_cenario1.npy"))
y2s = np.load(os.path.join(DATA,"y_cenario2.npy"), allow_pickle=True)
le = LabelEncoder().fit(["normal","alerta","critico"]); y2 = le.transform(y2s)
meta = pd.read_csv(os.path.join(DATA,"metadados_janelas.csv"))
m_te = (meta["conjunto"]=="teste").values
idx_tr_all = np.where(~m_te)[0]; idx_te = np.where(m_te)[0]
idx_dep, _ = train_test_split(idx_tr_all, train_size=N_DEPLOY, random_state=SEED, stratify=y1[idx_tr_all])
print(f"treino de implantacao={len(idx_dep)}  teste={len(idx_te)}")

def pipe_qsvc(com_extrator=True):
    passos = []
    if com_extrator:
        passos.append(("extrator", ExtratorFeaturesClassicas(janela=JANELA)))
    passos += [("std", StandardScaler()), ("pca", PCA(N_QUBITS, random_state=SEED)),
               ("smote", SMOTE(random_state=SEED)), ("ang", MinMaxScaler((LO, HI))),
               ("qsvc", QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=fmap()),
                             C=1.0, probability=True, random_state=SEED))]
    return ImbPipeline(passos)

def pipe_rf():
    return ImbPipeline([("extrator", ExtratorFeaturesClassicas(janela=JANELA)),
                        ("std", StandardScaler()), ("smote", SMOTE(random_state=SEED)),
                        ("clf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1))])

artefatos, registro = {}, []

def treinar(nome, pipe, X, y, cen):
    t0 = time.time(); pipe.fit(X[idx_dep], y[idx_dep]); t = time.time()-t0
    t0 = time.time(); pred = pipe.predict(X[idx_te]); t_inf = (time.time()-t0)/len(idx_te)*1000
    reg = {"artefato": nome, "cenario": cen, "n_treino": int(len(idx_dep)),
           "tempo_treino_s": round(t,2), "tempo_inferencia_ms_amostra": round(t_inf,4),
           "acuracia_teste": float(accuracy_score(y[idx_te], pred)),
           "f1_macro_teste": float(f1_score(y[idx_te], pred, average="macro", zero_division=0))}
    if cen == 1:
        reg["auc_teste"] = float(roc_auc_score(y[idx_te], pipe.predict_proba(X[idx_te])[:,1]))
        reg["f1_teste"] = float(f1_score(y[idx_te], pred, zero_division=0))
    else:
        reg["auc_ovr_teste"] = float(roc_auc_score(y[idx_te], pipe.predict_proba(X[idx_te]),
                                                   multi_class="ovr", average="macro"))
    if hasattr(pipe[-1], "support_vectors_") or hasattr(pipe[-1], "n_support_"):
        try: reg["n_vetores_suporte"] = int(np.sum(pipe[-1].n_support_))
        except Exception: pass
    artefatos[nome] = pipe; registro.append(reg)
    print(f"  {nome:34s} f1m={reg['f1_macro_teste']:.4f} t_tr={t:.1f}s t_inf={t_inf:.3f}ms/amostra", flush=True)
    return pipe

print("\nCenario 1 - deteccao de anomalias")
treinar("cen1_hibrido_qsvc",   pipe_qsvc(), F,  y1, 1)
treinar("cen1_quantico_puro_qsvc", pipe_qsvc(False), IN, y1, 1)
treinar("cen1_classico_rf",    pipe_rf(),   F,  y1, 1)

print("\nCenario 2 - predicao de manutencao")
treinar("cen2_hibrido_qsvc",   pipe_qsvc(), F,  y2, 2)
treinar("cen2_classico_rf",    pipe_rf(),   F,  y2, 2)

# --- VQC (cenario 2) --------------------------------------------------------
print("\nCenario 2 - VQC variacional (subconjunto reduzido por custo de simulacao)")
idx_v, _ = train_test_split(idx_tr_all, train_size=VQC_TREINO, random_state=SEED, stratify=y2[idx_tr_all])
ext = ExtratorFeaturesClassicas(janela=JANELA)
Fv = ext.transform(F[idx_v]); Fte_ext = ext.transform(F[idx_te])
std = StandardScaler().fit(Fv); pca = PCA(N_QUBITS, random_state=SEED).fit(std.transform(Fv))
Z = pca.transform(std.transform(Fv))
Z, yv = SMOTE(random_state=SEED).fit_resample(Z, y2[idx_v])
ang = MinMaxScaler((0, np.pi)).fit(Z)      # VQC tolera faixa mais ampla (ver Sprint 1)
A = ang.transform(Z)
B = np.clip(ang.transform(pca.transform(std.transform(Fte_ext))), 0, np.pi)
hist = []
t0 = time.time()
vqc = VQC(feature_map=ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear"),
          ansatz=RealAmplitudes(N_QUBITS, reps=2), optimizer=COBYLA(maxiter=VQC_MAXITER),
          sampler=StatevectorSampler(default_shots=1024, seed=SEED),
          interpret=lambda x: x % 3, output_shape=3,
          callback=lambda w, l: hist.append(float(l)))
vqc.fit(A, yv); t_vqc = time.time()-t0
t0 = time.time(); pv = np.asarray(vqc.predict(B)); t_inf_v = (time.time()-t0)/len(idx_te)*1000
reg_v = {"artefato": "cen2_vqc", "cenario": 2, "n_treino": int(len(yv)),
         "n_treino_original": int(len(idx_v)), "maxiter": VQC_MAXITER,
         "n_parametros": int(vqc.ansatz.num_parameters),
         "tempo_treino_s": round(t_vqc,1), "tempo_inferencia_ms_amostra": round(t_inf_v,4),
         "acuracia_teste": float(accuracy_score(y2[idx_te], pv)),
         "f1_macro_teste": float(f1_score(y2[idx_te], pv, average="macro", zero_division=0)),
         "perda_inicial": hist[0] if hist else None, "perda_final": hist[-1] if hist else None}
registro.append(reg_v)
print(f"  cen2_vqc  acc={reg_v['acuracia_teste']:.4f} f1m={reg_v['f1_macro_teste']:.4f} t={t_vqc:.0f}s")

# ---------------------------------------------------------------------------
for nome, obj in artefatos.items():
    with open(os.path.join(DEST, f"{nome}.pkl"), "wb") as f:
        pickle.dump(obj, f)
with open(os.path.join(DEST, "cen2_vqc.pkl"), "wb") as f:
    pickle.dump({"vqc_pesos": np.asarray(vqc.weights).tolist(),
                 "std": std, "pca": pca, "ang": ang,
                 "n_qubits": N_QUBITS, "ansatz_reps": 2, "fm_reps": 2,
                 "classes": list(le.classes_), "historico_perda": hist}, f)
with open(os.path.join(DEST, "label_encoder.pkl"), "wb") as f:
    pickle.dump(le, f)

manifesto = {
    "versao_modelos": "1.1.0",
    "entrada_dos_pipelines": ("janela bruta achatada (janela x 9 sensores); a extracao de "
                              "caracteristicas e o primeiro passo do proprio Pipeline"),
    "gerado_em": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "seed": SEED, "n_qubits": N_QUBITS,
    "faixa_angular_qsvc": cal["faixa_adotada"]["nome"],
    "feature_map": "ZZFeatureMap(reps=2, entanglement=linear)",
    "ansatz_vqc": "RealAmplitudes(reps=2)",
    "janela_min": info_feat["janela_min"],
    "passo_min": info_feat["passo_min"],
    "sensores": info_feat["sensores"],
    "descritores": info_feat["descritores"],
    "n_features_classicas": info_feat["n_features_classicas"],
    "classes_cenario2": list(le.classes_),
    "protocolo_avaliacao": info_feat["protocolo_avaliacao"],
    "artefatos": registro,
}
json.dump(manifesto, open(os.path.join(DEST,"manifesto_modelos.json"),"w",encoding="utf-8"),
          indent=2, ensure_ascii=False)
json.dump(manifesto, open(os.path.join(RES,"manifesto_modelos.json"),"w",encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"\nArtefatos exportados para {DEST}")
print(pd.DataFrame(registro).to_string(index=False))
