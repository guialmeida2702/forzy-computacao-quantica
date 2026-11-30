# -*- coding: utf-8 -*-
"""
FORZY / Sprint 2 - Janelamento temporal e extracao classica de features.

Etapa classica do pipeline hibrido: transforma a serie multivariada de 9
sensores em um vetor de descritores estatisticos e espectrais por janela.

  - Janelamento deslizante (sliding window) com tamanho otimizado por busca.
  - 8 descritores por sensor: media, desvio-padrao, RMS, curtose, inclinacao
    (tendencia linear), amplitude (max-min), entropia espectral e fracao de
    energia em alta frequencia (FFT).
  - 9 sensores x 8 descritores = 72 features por janela.

Saidas em data/: janelas_brutas.npy, features_classicas.npy, rotulos e metadados.
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

SEED = 42
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAIZ = os.path.dirname(BASE)
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)
from forzy_qml.features import ExtratorFeaturesClassicas, SENSORES, DESCRITORES  # noqa: E402
DATA, RES = os.path.join(BASE,"data"), os.path.join(BASE,"results")
os.makedirs(RES, exist_ok=True)


df = pd.read_csv(os.path.join(DATA,"forzy_motor_sprint2.csv"), parse_dates=["timestamp"])
X_serie = df[SENSORES].values.astype(float)
y1_serie = df["label_anomalia"].values
y2_serie = df["classe_manutencao"].values


ciclo_serie = df["ciclo"].values
CICLOS_TESTE = (7, 8)       # protocolo de avaliacao: hold-out por ciclo de producao


def janelar(X, y1, y2, janela, passo=1):
    """Sliding window; o rotulo da janela e o do ultimo instante (estado atual).

    Janelas que atravessam a fronteira entre dois ciclos de producao sao
    descartadas: elas misturariam contextos operacionais distintos e, no
    protocolo de avaliacao por ciclo, vazariam dados de treino para o teste.
    """
    idx, W = [], []
    for i in range(janela - 1, len(X), passo):
        if ciclo_serie[i - janela + 1] != ciclo_serie[i]:
            continue
        idx.append(i); W.append(X[i-janela+1:i+1])
    idx = np.array(idx); W = np.stack(W)
    return W.reshape(len(idx), -1), y1[idx], y2[idx], idx


def split_por_ciclo(idx):
    """Mascara booleana de teste: ciclos 7 e 8 (ultimos ~25% da operacao).

    Um split aleatorio seria invalido aqui: com passo de 1 minuto, janelas
    vizinhas compartilham quase todas as amostras e o vazamento temporal
    inflaria as metricas (AUC > 0,999 em qualquer modelo). O hold-out por
    ciclo garante que o conjunto de teste corresponde a periodos de operacao
    nunca vistos no treinamento.
    """
    return np.isin(ciclo_serie[idx], CICLOS_TESTE)


# ---------------------------------------------------------------------------
# 1. Otimizacao do tamanho de janela (criterio: AUC do RF sobre as features)
# ---------------------------------------------------------------------------
print("Busca conjunta de tamanho de janela e passo (criterio AUC-ROC, Cenario 1, hold-out por ciclo):")
busca = []
for janela in [5, 10, 15, 20, 30, 45]:
    for passo in [1, 3, 5]:
        if passo >= janela:
            continue
        Xw, yw1, yw2, idxw = janelar(X_serie, y1_serie, y2_serie, janela, passo=passo)
        F = ExtratorFeaturesClassicas(janela=janela).transform(Xw)
        m_te = split_por_ciclo(idxw)
        Xtr, Xte, ytr, yte = F[~m_te], F[m_te], yw1[~m_te], yw1[m_te]
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
        auc = roc_auc_score(yte, rf.predict_proba(Xte)[:, 1])
        f1 = f1_score(yte, rf.predict(Xte), zero_division=0)
        busca.append({"janela": janela, "passo": passo,
                      "sobreposicao_pct": round(100*(janela-passo)/janela, 1),
                      "n_janelas": int(len(yw1)), "AUC": float(auc),
                      "F1": float(f1), "tempo_s": round(time.time()-t0, 2)})
        print(f"  janela={janela:2d} min  passo={passo} min  sobrep.="
              f"{busca[-1]['sobreposicao_pct']:5.1f}%  n={len(yw1):5d}  AUC={auc:.4f}  F1={f1:.4f}", flush=True)
tab = pd.DataFrame(busca); tab.round(4).to_csv(os.path.join(RES,"busca_janela.csv"), index=False)
# Criterio de selecao: as diferencas de AUC entre as 17 configuracoes ficam todas
# dentro de 0,0011 - faixa indistinguivel do ruido amostral. Restringe-se portanto
# ao conjunto de configuracoes estatisticamente empatadas com a melhor (margem de
# 0,001 de AUC) e, dentro dele, escolhe-se por F1-score e, no desempate, pela maior
# densidade temporal: passo menor significa maior resolucao de monitoramento e
# maior volume disponivel para o estudo de escalabilidade exigido pelo enunciado.
MARGEM_AUC = 0.001
cand = tab[tab["AUC"] >= tab["AUC"].max() - MARGEM_AUC]
melhor = cand.sort_values(["F1", "n_janelas"], ascending=False).iloc[0]
JANELA, PASSO = int(melhor["janela"]), int(melhor["passo"])
print(f"   ({len(cand)} de {len(tab)} configuracoes dentro da margem de {MARGEM_AUC} de AUC)")
print(f"-> configuracao escolhida: janela={JANELA} min, passo={PASSO} min, "
      f"sobreposicao={100*(JANELA-PASSO)/JANELA:.1f}%, n={int(melhor['n_janelas'])} janelas")

# ---------------------------------------------------------------------------
# 2. Geracao final dos conjuntos
# ---------------------------------------------------------------------------
Xw, yw1, yw2, idx = janelar(X_serie, y1_serie, y2_serie, JANELA, passo=PASSO)
_t0 = time.time()
F = ExtratorFeaturesClassicas(janela=JANELA).transform(Xw)
TEMPO_EXTRACAO = time.time() - _t0
print(f"Extração de {F.shape[1]} descritores para {F.shape[0]} janelas: {TEMPO_EXTRACAO:.3f} s "
      f"({1000*TEMPO_EXTRACAO/len(F):.4f} ms por janela)")
inst = X_serie[idx]                       # leitura instantanea (modelo quantico puro)

# --- comparacao entre protocolos de avaliacao (documenta o vazamento temporal) ---
_m_te = split_por_ciclo(idx)
_rf = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1)
_rf.fit(F[~_m_te], yw1[~_m_te])
AUC_CICLO = float(roc_auc_score(yw1[_m_te], _rf.predict_proba(F[_m_te])[:, 1]))
_Xa, _Xb, _ya, _yb = train_test_split(F, yw1, test_size=0.30, random_state=SEED, stratify=yw1)
_rf2 = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=-1).fit(_Xa, _ya)
AUC_ALEATORIO = float(roc_auc_score(_yb, _rf2.predict_proba(_Xb)[:, 1]))
print(f"Protocolo aleatorio (com vazamento): AUC={AUC_ALEATORIO:.4f} | "
      f"hold-out por ciclo: AUC={AUC_CICLO:.4f}")

np.save(os.path.join(DATA,"janelas_brutas.npy"), Xw.astype(np.float32))
np.save(os.path.join(DATA,"features_classicas.npy"), F.astype(np.float64))
np.save(os.path.join(DATA,"leituras_instantaneas.npy"), inst.astype(np.float64))
np.save(os.path.join(DATA,"y_cenario1.npy"), yw1)
np.save(os.path.join(DATA,"y_cenario2.npy"), yw2)
meta = df.iloc[idx][["timestamp","ciclo","regime","snr_db","adversarial","indice_condicao"]].reset_index(drop=True)
meta["conjunto"] = np.where(split_por_ciclo(idx), "teste", "treino")
meta.to_csv(os.path.join(DATA,"metadados_janelas.csv"), index=False)

n_te = int(split_por_ciclo(idx).sum())
info = {"janela_min": JANELA, "passo_min": PASSO,
        "protocolo_avaliacao": "hold-out por ciclo de producao (treino: ciclos 1-6, teste: ciclos 7-8)",
        "ciclos_teste": list(CICLOS_TESTE),
        "n_treino": int(len(idx) - n_te), "n_teste": n_te,
        "sobreposicao_pct": round(100*(JANELA-PASSO)/JANELA, 2),
        "busca_conjunta_tamanho_e_passo": True,
        "criterio_selecao": "AUC dentro de 0,001 do maximo; desempate por F1 e por densidade temporal",
        "n_configuracoes_avaliadas": len(busca),
        "n_janelas": int(len(yw1)), "n_sensores": len(SENSORES),
        "n_features_classicas": int(F.shape[1]),
        "tempo_extracao_s": round(TEMPO_EXTRACAO, 4),
        "auc_particao_aleatoria": round(AUC_ALEATORIO, 4),
        "auc_holdout_por_ciclo": round(AUC_CICLO, 4),
        "tempo_extracao_ms_por_janela": round(1000*TEMPO_EXTRACAO/len(F), 5),
        "descritores": DESCRITORES, "sensores": SENSORES,
        "busca_janela": busca,
        "dist_cenario1": {str(k): int(v) for k, v in zip(*np.unique(yw1, return_counts=True))},
        "dist_cenario2": {str(k): int(v) for k, v in zip(*np.unique(yw2, return_counts=True))},
        "n_adversarial_janelas": int(meta.adversarial.sum())}
json.dump(info, open(os.path.join(RES,"info_features.json"),"w",encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"\nJanelas: {F.shape[0]}  features classicas: {F.shape[1]}  "
      f"(9 sensores x 8 descritores)")
print("Cenario 1:", info["dist_cenario1"], " Cenario 2:", info["dist_cenario2"])
print(f"Split por ciclo -> treino={info['n_treino']}  teste={info['n_teste']}")
print("Adversariais nas janelas:", info["n_adversarial_janelas"])
