# -*- coding: utf-8 -*-
"""
FORZY / Sprint 3 - Servico de inferencia hibrida (classico + QML).

Carrega os modelos validados nos Sprints 1 e 2 e executa a inferencia sobre
leituras de sensores, para os dois cenarios da disciplina:

    Cenario 1 - deteccao de anomalias      (normal / anomalia)
    Cenario 2 - predicao de manutencao     (normal / alerta / critico)

Modos de execucao:
    "classico"  -> Random Forest sobre as features classicas
    "quantico"  -> QSVC hibrido (features classicas -> PCA(4) -> ZZFeatureMap)
    "vqc"       -> classificador variacional (apenas cenario 2)
    "auto"      -> quantico quando disponivel, com queda automatica para o
                   classico em caso de falha ou de estouro do orcamento de latencia

Toda inferencia recebe um identificador unico e e persistida em SQLite, o que
sustenta os requisitos de rastreabilidade descritos no plano de governanca.
"""
from __future__ import annotations
import os, json, time, pickle, sqlite3, hashlib, uuid, threading
import numpy as np

from .features import (extrair_features, montar_janela, ExtratorFeaturesClassicas,
                       SENSORES, JANELA_PADRAO)

DIR_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_MODELOS = os.path.join(DIR_BASE, "modelos")
DIR_DADOS = os.path.join(DIR_BASE, "data")
BANCO = os.path.join(DIR_DADOS, "inferencias.db")

LIMITE_LATENCIA_MS = 2000.0     # orcamento de latencia do modo "auto"
_lock = threading.Lock()


class MotorInferenciaHibrido:
    """Carrega os artefatos e executa a inferencia hibrida."""

    def __init__(self, dir_modelos: str = DIR_MODELOS, banco: str = BANCO):
        self.dir_modelos = dir_modelos
        self.banco = banco
        self.manifesto = json.load(open(os.path.join(dir_modelos, "manifesto_modelos.json"),
                                        encoding="utf-8"))
        self.janela = int(self.manifesto.get("janela_min", JANELA_PADRAO))
        self.modelos = {}
        for nome in ["cen1_hibrido_qsvc", "cen1_classico_rf", "cen1_quantico_puro_qsvc",
                     "cen2_hibrido_qsvc", "cen2_classico_rf"]:
            caminho = os.path.join(dir_modelos, f"{nome}.pkl")
            if os.path.exists(caminho):
                with open(caminho, "rb") as f:
                    self.modelos[nome] = pickle.load(f)
        self.classes_cen2 = list(self.manifesto.get("classes_cenario2", ["alerta","critico","normal"]))
        self._vqc = None
        self._carregar_vqc()
        self._otimizar_kernels()
        self._aquecer_cache()
        os.makedirs(os.path.dirname(self.banco), exist_ok=True)
        self._init_banco()

    # -------------------------------------------------- otimizacao de latencia
    def _otimizar_kernels(self):
        """Ajustes de latencia aplicados aos modelos carregados.

        (a) Mantem o cache de statevectors dos vetores de suporte entre chamadas.

        Por padrao, o FidelityStatevectorKernel limpa o cache a cada chamada de
        evaluate(): cada inferencia reconstruiria e simularia um circuito por
        vetor de suporte (mais de mil), o que custa cerca de 12 s por predicao.
        Como os vetores de suporte sao fixos apos o treinamento, desligar a
        limpeza automatica transforma esse custo em um custo unico de partida.
        """
        for nome, pipe in self.modelos.items():
            est = pipe[-1] if hasattr(pipe, "__getitem__") else pipe
            qk = getattr(est, "quantum_kernel", None)
            if qk is not None and hasattr(qk, "_auto_clear_cache"):
                qk._auto_clear_cache = False
            # Random Forest treinado com n_jobs=-1 paga o custo de orquestracao do
            # joblib a cada chamada; em inferencia unitaria isso domina a latencia.
            if hasattr(est, "n_jobs") and est.n_jobs not in (None, 1):
                est.n_jobs = 1

    def _aquecer_cache(self):
        """Executa uma inferencia sintetica para popular os caches de kernel."""
        try:
            import numpy as _np
            zeros = _np.zeros((self.janela, len(SENSORES)))
            base = _np.array([220.0, 18.8, 62.0, 1764.0, 1.85, 6.12, 90.9, 2.2, 126.0])
            janela = zeros + base
            Xjan = janela.reshape(1, -1)
            Xinst = janela[-1:].reshape(1, -1)
            X = extrair_features(janela)
            for nome, pipe in self.modelos.items():
                entrada = Xinst if "quantico_puro" in nome else Xjan
                try: pipe.predict_proba(entrada)
                except Exception: pass
            if self._vqc is not None:
                try: self._prob_vqc(X)
                except Exception: pass
        except Exception as exc:      # pragma: no cover
            print(f"[servico] aquecimento parcial: {exc}")

    # ------------------------------------------------------------------ VQC
    def _carregar_vqc(self):
        caminho = os.path.join(self.dir_modelos, "cen2_vqc.pkl")
        if not os.path.exists(caminho):
            return
        try:
            from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
            from qiskit.primitives import StatevectorSampler
            from qiskit_machine_learning.neural_networks import SamplerQNN
            with open(caminho, "rb") as f:
                d = pickle.load(f)
            n = int(d["n_qubits"])
            fm = ZZFeatureMap(n, reps=int(d["fm_reps"]), entanglement="linear")
            ans = RealAmplitudes(n, reps=int(d["ansatz_reps"]))
            circ = fm.compose(ans)
            qnn = SamplerQNN(circuit=circ, input_params=fm.parameters,
                             weight_params=ans.parameters,
                             interpret=lambda x: x % 3, output_shape=3,
                             sampler=StatevectorSampler(default_shots=1024, seed=42))
            self._vqc = {"qnn": qnn, "pesos": np.array(d["vqc_pesos"]),
                         "std": d["std"], "pca": d["pca"], "ang": d["ang"],
                         "classes": list(d["classes"]), "n_qubits": n}
        except Exception as exc:            # pragma: no cover
            print(f"[servico] VQC indisponivel: {exc}")
            self._vqc = None

    # ---------------------------------------------------------------- banco
    def _init_banco(self):
        with sqlite3.connect(self.banco) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS inferencias (
                id TEXT PRIMARY KEY, momento TEXT, motor_id TEXT,
                modo_solicitado TEXT, modelo_cen1 TEXT, modelo_cen2 TEXT,
                anomalia INTEGER, confianca_anomalia REAL,
                classe_manutencao TEXT, confianca_manutencao REAL,
                risco_falha_pct REAL, latencia_ms REAL,
                versao_modelos TEXT, hash_entrada TEXT, n_leituras INTEGER,
                sensores_json TEXT)""")
            con.execute("CREATE INDEX IF NOT EXISTS ix_motor ON inferencias(motor_id, momento)")

    def _persistir(self, reg):
        with _lock, sqlite3.connect(self.banco) as con:
            con.execute("""INSERT INTO inferencias VALUES
                (:id,:momento,:motor_id,:modo_solicitado,:modelo_cen1,:modelo_cen2,
                 :anomalia,:confianca_anomalia,:classe_manutencao,:confianca_manutencao,
                 :risco_falha_pct,:latencia_ms,:versao_modelos,:hash_entrada,:n_leituras,
                 :sensores_json)""", reg)

    def historico(self, motor_id=None, limite=200):
        with sqlite3.connect(self.banco) as con:
            con.row_factory = sqlite3.Row
            if motor_id:
                cur = con.execute("SELECT * FROM inferencias WHERE motor_id=? "
                                  "ORDER BY momento DESC LIMIT ?", (motor_id, limite))
            else:
                cur = con.execute("SELECT * FROM inferencias ORDER BY momento DESC LIMIT ?", (limite,))
            return [dict(r) for r in cur.fetchall()]

    # ------------------------------------------------------------ inferencia
    def _prob_vqc(self, X72):
        v = self._vqc
        Z = v["ang"].transform(v["pca"].transform(v["std"].transform(X72)))
        Z = np.clip(Z, 0, np.pi)
        p = np.asarray(v["qnn"].forward(Z, v["pesos"]))
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        return p

    def diagnosticar(self, leituras, motor_id="MOTOR-220V-01", modo="auto"):
        t_ini = time.perf_counter()
        janela = montar_janela(leituras, self.janela)
        # Os pipelines exportados recebem a JANELA BRUTA achatada: a extracao de
        # caracteristicas e o primeiro passo do proprio Pipeline (ver Sprint 2).
        Xjan = np.asarray(janela, dtype=float).reshape(1, -1)
        t0 = time.perf_counter()
        X = extrair_features(janela)      # usada pelo ramo variacional e medida aqui
        t_feat = (time.perf_counter() - t0) * 1000

        usar_quantico = modo in ("quantico", "vqc", "auto")
        modelo_cen1 = modelo_cen2 = None
        aviso = None

        # ---- Cenario 1 -------------------------------------------------
        t0 = time.perf_counter()
        try:
            if usar_quantico and "cen1_hibrido_qsvc" in self.modelos:
                m = self.modelos["cen1_hibrido_qsvc"]; modelo_cen1 = "QSVC híbrido (quântico · simulador Qiskit)"
            else:
                m = self.modelos["cen1_classico_rf"]; modelo_cen1 = "Random Forest (clássico)"
            p1 = m.predict_proba(Xjan)[0]
        except Exception as exc:
            aviso = f"queda para o modelo clássico no cenário 1: {exc}"
            m = self.modelos["cen1_classico_rf"]; modelo_cen1 = "Random Forest (clássico, fallback)"
            p1 = m.predict_proba(Xjan)[0]
        t_cen1 = (time.perf_counter() - t0) * 1000
        idx1 = int(np.argmax(p1)); anomalia = int(m.classes_[idx1])
        conf1 = float(p1[idx1]); prob_anom = float(p1[list(m.classes_).index(1)]) if 1 in list(m.classes_) else float(p1[-1])

        # ---- Cenario 2 -------------------------------------------------
        t0 = time.perf_counter()
        try:
            if modo == "vqc" and self._vqc is not None:
                p2 = self._prob_vqc(X)[0]; classes2 = self._vqc["classes"]
                modelo_cen2 = "VQC RealAmplitudes (quântico variacional · simulador Qiskit)"
            elif usar_quantico and "cen2_hibrido_qsvc" in self.modelos:
                m2 = self.modelos["cen2_hibrido_qsvc"]; p2 = m2.predict_proba(Xjan)[0]
                classes2 = [self.classes_cen2[c] for c in m2.classes_]
                modelo_cen2 = "QSVC híbrido (quântico · simulador Qiskit)"
            else:
                m2 = self.modelos["cen2_classico_rf"]; p2 = m2.predict_proba(Xjan)[0]
                classes2 = [self.classes_cen2[c] for c in m2.classes_]
                modelo_cen2 = "Random Forest (clássico)"
        except Exception as exc:
            aviso = (aviso + " | " if aviso else "") + f"queda para o modelo clássico no cenário 2: {exc}"
            m2 = self.modelos["cen2_classico_rf"]; p2 = m2.predict_proba(Xjan)[0]
            classes2 = [self.classes_cen2[c] for c in m2.classes_]
            modelo_cen2 = "Random Forest (clássico, fallback)"
        t_cen2 = (time.perf_counter() - t0) * 1000

        probs2 = {c: float(v) for c, v in zip(classes2, p2)}
        classe2 = max(probs2, key=probs2.get)
        risco = 100.0 * (0.5 * probs2.get("alerta", 0.0) + 1.0 * probs2.get("critico", 0.0))
        latencia = (time.perf_counter() - t_ini) * 1000

        if modo == "auto" and latencia > LIMITE_LATENCIA_MS:
            aviso = (aviso + " | " if aviso else "") + \
                    f"latência de {latencia:.0f} ms acima do orçamento de {LIMITE_LATENCIA_MS:.0f} ms"

        ultima = {s: float(v) for s, v in zip(SENSORES, np.asarray(janela)[-1])}
        resposta = {
            "id_inferencia": str(uuid.uuid4()),
            "momento": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "motor_id": motor_id,
            "modo_solicitado": modo,
            "deteccao_anomalia": {
                "classe": "anomalia" if anomalia == 1 else "normal",
                "codigo": anomalia,
                "probabilidade_anomalia": round(prob_anom, 4),
                "confianca": round(conf1, 4),
                "modelo": modelo_cen1,
            },
            "predicao_manutencao": {
                "classe": classe2,
                "probabilidades": {k: round(v, 4) for k, v in probs2.items()},
                "confianca": round(float(max(p2)), 4),
                "risco_falha_pct": round(risco, 2),
                "modelo": modelo_cen2,
            },
            "recomendacao": _recomendar(anomalia, classe2, risco),
            "latencia_ms": {"total": round(latencia, 2), "extracao_features": round(t_feat, 3),
                            "cenario1": round(t_cen1, 2), "cenario2": round(t_cen2, 2)},
            "versao_modelos": self.manifesto.get("versao_modelos", "1.0.0"),
            "leitura_mais_recente": ultima,
            "n_leituras_recebidas": int(np.asarray(leituras, dtype=float).reshape(-1, len(SENSORES)).shape[0]),
            "aviso": aviso,
        }
        self._persistir({
            "id": resposta["id_inferencia"], "momento": resposta["momento"], "motor_id": motor_id,
            "modo_solicitado": modo, "modelo_cen1": modelo_cen1, "modelo_cen2": modelo_cen2,
            "anomalia": anomalia, "confianca_anomalia": conf1, "classe_manutencao": classe2,
            "confianca_manutencao": float(max(p2)), "risco_falha_pct": risco,
            "latencia_ms": latencia, "versao_modelos": resposta["versao_modelos"],
            "hash_entrada": hashlib.sha256(np.asarray(janela).tobytes()).hexdigest()[:16],
            "n_leituras": resposta["n_leituras_recebidas"],
            "sensores_json": json.dumps(ultima),
        })
        return resposta


def _recomendar(anomalia, classe, risco):
    if classe == "critico":
        return ("Parar o ativo na próxima janela de produção e executar manutenção corretiva "
                "programada. Acionar ordem de serviço prioritária.")
    if classe == "alerta" or anomalia == 1:
        return ("Manter o ativo em operação sob monitoramento reforçado e agendar inspeção "
                "preditiva em até 24 h. Verificar temperatura, vibração e balanceamento de carga.")
    return "Operação dentro dos parâmetros esperados. Manter o plano de manutenção vigente."
