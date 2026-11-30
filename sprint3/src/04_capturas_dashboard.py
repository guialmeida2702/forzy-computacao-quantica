# -*- coding: utf-8 -*-
"""
FORZY / Sprint 3 - Capturas do dashboard.

Sobe a API (uvicorn) e o dashboard (Streamlit), aguarda a renderizacao e grava
capturas de tela em tres estados operacionais distintos do ativo.
"""
import os, sys, time, subprocess, signal, json
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _aparar(caminho, margem=40):
    """Remove a faixa uniforme no rodape da captura (viewport maior que o conteudo)."""
    try:
        from PIL import Image
        import numpy as _np
        im = Image.open(caminho).convert("RGB")
        a = _np.asarray(im)
        # ignora a faixa lateral (barra de navegacao) ao medir a uniformidade
        a_dir = a[:, int(a.shape[1] * 0.35):, :]
        linha_uniforme = (a_dir.std(axis=(1, 2)) < 1.0)
        fim = len(linha_uniforme)
        while fim > 1 and linha_uniforme[fim-1]:
            fim -= 1
        fim = min(a.shape[0], fim + margem)
        if fim < a.shape[0]:
            im.crop((0, 0, im.size[0], fim)).save(caminho)
    except Exception as exc:
        print("aviso ao aparar captura:", exc)

FIG = os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)
PORTA_API, PORTA_DASH = 8078, 8501

env = dict(os.environ, FORZY_API=f"http://127.0.0.1:{PORTA_API}")
api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1",
                        "--port", str(PORTA_API), "--log-level", "warning"],
                       cwd=BASE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
dash = None
try:
    for _ in range(120):
        try:
            if requests.get(f"http://127.0.0.1:{PORTA_API}/saude", timeout=30).status_code == 200: break
        except Exception: pass
        time.sleep(1)
    print("API no ar")

    dash = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                             "--server.port", str(PORTA_DASH), "--server.headless", "true",
                             "--browser.gatherUsageStats", "false",
                             "--server.fileWatcherType", "none"],
                            cwd=BASE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            if requests.get(f"http://127.0.0.1:{PORTA_DASH}/_stcore/health", timeout=3).ok: break
        except Exception: pass
        time.sleep(1)
    print("dashboard no ar")
    time.sleep(6)

    from playwright.sync_api import sync_playwright
    # instantes escolhidos no dataset (ciclos 7 e 8, hold-out): normal, alerta e critico
    import pandas as pd
    ds = os.path.abspath(os.path.join(BASE, "..", "sprint2", "data", "forzy_motor_sprint2.csv"))
    df = pd.read_csv(ds)
    alvos = {}
    for classe in ["normal", "alerta", "critico"]:
        idxs = df.index[(df.classe_manutencao == classe) & (df.ciclo.isin([7, 8]))]
        alvos[classe] = int(idxs[len(idxs)//2])
    print("instantes:", alvos)

    # popula o historico com uma varredura da operacao, para que o painel exiba
    # uma trajetoria de risco realista nas capturas
    SENS9 = ["tensao_V","corrente_A","temperatura_C","rotacao_RPM","vibracao_mm_s",
             "pressao_bar","eficiencia_pct","thd_tensao_pct","corrente_partida_A"]
    passo = max(1, (len(df) - 15) // 28)
    for pos in range(1600, min(len(df), 1600 + 28*passo), passo):
        leituras = [{k: float(v) for k, v in r.items()}
                    for r in df.loc[pos-14:pos, SENS9].to_dict(orient="records")]
        try:
            requests.post(f"http://127.0.0.1:{PORTA_API}/v1/predicao",
                          json={"motor_id": "MOTOR-220V-01", "modo": "quantico",
                                "leituras": leituras}, timeout=60)
        except Exception:
            break
    print("historico populado")

    with sync_playwright() as pw:
        nav = pw.chromium.launch(args=["--no-sandbox"])
        pag = nav.new_page(viewport={"width": 1560, "height": 2320}, device_scale_factor=2)
        for classe, pos in alvos.items():
            modo = "vqc" if classe == "alerta" else "quantico"
            url = f"http://127.0.0.1:{PORTA_DASH}/?pos={pos}&modo={modo}"
            pag.goto(url, wait_until="networkidle", timeout=120000)
            pag.wait_for_timeout(9000)
            destino = os.path.join(FIG, f"s3_dashboard_{classe}.png")
            pag.screenshot(path=destino, full_page=True)
            _aparar(destino)
            print("captura:", destino, os.path.getsize(destino)//1024, "KB")
        nav.close()
finally:
    for p in (dash, api):
        if p and p.poll() is None:
            p.send_signal(signal.SIGINT); time.sleep(1.5)
            if p.poll() is None: p.kill()
