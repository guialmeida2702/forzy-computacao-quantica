# -*- coding: utf-8 -*-
"""
FORZY / Sprint 3 - Teste funcional da API e coleta dos exemplos de uso.

Sobe o servidor uvicorn, exercita todos os endpoints, mede a latencia HTTP e
grava os pares requisicao/resposta usados na documentacao do relatorio.
"""
import os, sys, json, time, subprocess, signal
import numpy as np, pandas as pd, requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results"); os.makedirs(RES, exist_ok=True)
DS = os.path.abspath(os.path.join(BASE, "..", "sprint2", "data", "forzy_motor_sprint2.csv"))
SENS = ["tensao_V","corrente_A","temperatura_C","rotacao_RPM","vibracao_mm_s",
        "pressao_bar","eficiencia_pct","thd_tensao_pct","corrente_partida_A"]
URL = "http://127.0.0.1:8077"

proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app",
                         "--host", "127.0.0.1", "--port", "8077", "--log-level", "warning"],
                        cwd=BASE, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            if requests.get(f"{URL}/saude", timeout=30).status_code == 200: break
        except Exception: pass
        time.sleep(1)
    else:
        raise RuntimeError("API nao respondeu")

    df = pd.read_csv(DS)
    teste = df[df.ciclo.isin([7, 8])].reset_index(drop=True)
    idx_norm = teste.index[teste.classe_manutencao == "normal"][300]
    idx_crit = teste.index[teste.classe_manutencao == "critico"][60]
    idx_alerta = teste.index[teste.classe_manutencao == "alerta"][20]

    def janela(i):
        return [{k: float(v) for k, v in row.items()}
                for row in teste.loc[i-14:i, SENS].to_dict(orient="records")]

    exemplos = {}
    exemplos["GET /saude"] = {"requisicao": f"GET {URL}/saude",
                              "resposta": requests.get(f"{URL}/saude", timeout=20).json()}
    exemplos["GET /modelos"] = {"requisicao": f"GET {URL}/modelos",
                                "resposta": requests.get(f"{URL}/modelos", timeout=20).json()}

    lat = {}
    for rotulo, idx, modo in [("normal_classico", idx_norm, "classico"),
                              ("normal_quantico", idx_norm, "quantico"),
                              ("alerta_quantico", idx_alerta, "quantico"),
                              ("critico_quantico", idx_crit, "quantico"),
                              ("critico_vqc", idx_crit, "vqc")]:
        corpo = {"motor_id": "MOTOR-220V-01", "modo": modo, "leituras": janela(idx)}
        t0 = time.perf_counter()
        r = requests.post(f"{URL}/v1/predicao", json=corpo, timeout=180)
        dt = (time.perf_counter()-t0)*1000
        r.raise_for_status()
        exemplos[f"POST /v1/predicao ({rotulo})"] = {
            "requisicao": {"metodo": "POST", "url": "/v1/predicao",
                           "corpo_resumido": {"motor_id": corpo["motor_id"], "modo": corpo["modo"],
                                              "n_leituras": len(corpo["leituras"]),
                                              "ultima_leitura": corpo["leituras"][-1]}},
            "resposta": r.json(), "latencia_http_ms": round(dt, 2),
            "verdade_de_referencia": {"regime": teste.loc[idx,"regime"],
                                      "label_anomalia": int(teste.loc[idx,"label_anomalia"]),
                                      "classe_manutencao": teste.loc[idx,"classe_manutencao"]}}
        lat[rotulo] = dt
        print(f"  {rotulo:20s} HTTP {dt:8.1f} ms -> anomalia="
              f"{r.json()['deteccao_anomalia']['classe']:8s} manutencao="
              f"{r.json()['predicao_manutencao']['classe']:8s} "
              f"(real: {teste.loc[idx,'classe_manutencao']})", flush=True)

    corpo_lote = {"motor_id": "MOTOR-220V-01", "modo": "quantico",
                  "janelas": [janela(idx_norm), janela(idx_alerta), janela(idx_crit)]}
    t0 = time.perf_counter(); rl = requests.post(f"{URL}/v1/predicao/lote", json=corpo_lote, timeout=300)
    lat["lote_3"] = (time.perf_counter()-t0)*1000; rl.raise_for_status()
    exemplos["POST /v1/predicao/lote"] = {
        "requisicao": {"metodo": "POST", "url": "/v1/predicao/lote", "n_janelas": 3, "modo": "quantico"},
        "resposta_resumida": {"n": rl.json()["n"],
                              "classes": [x["predicao_manutencao"]["classe"] for x in rl.json()["resultados"]]},
        "latencia_http_ms": round(lat["lote_3"], 2)}

    h = requests.get(f"{URL}/v1/historico", params={"motor_id":"MOTOR-220V-01","limite":5}, timeout=30).json()
    exemplos["GET /v1/historico"] = {"requisicao": "GET /v1/historico?motor_id=MOTOR-220V-01&limite=5",
                                     "resposta": h}
    # erro de validacao (contrato)
    rerr = requests.post(f"{URL}/v1/predicao", json={"motor_id":"X","modo":"quantico","leituras":[]}, timeout=30)
    exemplos["POST /v1/predicao (erro de validacao)"] = {
        "requisicao": {"leituras": [], "observacao": "lista vazia viola min_length=1"},
        "codigo_http": rerr.status_code, "resposta": rerr.json()}

    esquema = requests.get(f"{URL}/openapi.json", timeout=30).json()
    rotas = sorted(esquema["paths"].keys())
    json.dump({"url_base": URL, "rotas": rotas, "latencia_http_ms": lat, "exemplos": exemplos},
              open(os.path.join(RES,"exemplos_api.json"),"w",encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print("\nrotas publicadas:", rotas)
    print("exemplos gravados em results/exemplos_api.json")
finally:
    proc.send_signal(signal.SIGINT); time.sleep(2)
    if proc.poll() is None: proc.kill()
