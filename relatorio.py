"""Geracao de relatorio PDF completo do treinamento e historico do modelo."""

from __future__ import annotations

import base64
import io
from datetime import datetime
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import numpy as np
from PIL import Image


def _decodificar_data_uri(data_uri: str | None) -> np.ndarray | None:
    if not data_uri or "," not in data_uri:
        return None
    _, b64 = data_uri.split(",", 1)
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"))


def _nova_pagina() -> Figure:
    fig = Figure(figsize=(8.27, 11.69), dpi=150)  # A4 retrato
    fig.patch.set_facecolor("#ffffff")
    return fig


def _rodape(fig: Figure, num_pagina: int, total_paginas: int, titulo_modelo: str) -> None:
    fig.text(
        0.06,
        0.025,
        f"NeuroLab · {titulo_modelo}",
        fontsize=8,
        color="#64748b",
    )
    fig.text(
        0.94,
        0.025,
        f"Página {num_pagina} de {total_paginas}",
        fontsize=8,
        color="#64748b",
        ha="right",
    )


def _estilizar_tabela(
    tabela,
    *,
    cor_cabecalho: str = "#1e293b",
    cor_linha_par: str = "#f8fafc",
    destacar_ultima_linha: bool = False,
    fonte: float = 8.0,
) -> None:
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(fonte)
    celulas = tabela.get_celld()
    max_row = max(r for r, _ in celulas)
    for (row, col), cell in celulas.items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor(cor_cabecalho)
            cell.set_text_props(color="#ffffff", weight="bold")
        elif destacar_ultima_linha and row == max_row:
            cell.set_facecolor("#dbeafe")
            cell.set_text_props(color="#1e3a8a", weight="bold" if col == 0 else "normal")
        else:
            cell.set_facecolor(cor_linha_par if row % 2 == 0 else "#ffffff")
            cell.set_text_props(color="#0f172a")


def _pagina_resumo(resultado: dict[str, Any], gerado_em: str) -> Figure:
    fig = _nova_pagina()

    # Cabecalho
    fig.text(0.06, 0.945, "NeuroLab — Relatório de Treinamento", fontsize=17, fontweight="bold", color="#0f172a")
    fig.text(
        0.06,
        0.922,
        f"{resultado['modelo_nome']}  ·  Base: {resultado['base_nome']}  ·  Gerado em {gerado_em}",
        fontsize=9.5,
        color="#475569",
    )
    ax_line = fig.add_axes([0.06, 0.908, 0.88, 0.002])
    ax_line.set_axis_off()
    ax_line.axhline(0.5, color="#2563eb", linewidth=2)

    # KPIs principais
    fig.text(0.06, 0.882, "1. Métricas Finais de Desempenho", fontsize=11.5, fontweight="bold", color="#0f172a")
    kpis = [
        ("Acurácia Treino", f"{resultado['acc_treino_pct']:.1f}%", f"{resultado['n_treino']} amostras"),
        ("Acurácia Teste", f"{resultado['acc_teste_pct']:.1f}%", f"{resultado['n_teste']} amostras"),
        ("Perda Final (Treino)", f"{resultado['perda_final']:.4f}", f"Época {resultado['epocas']}"),
        ("Perda Final (Teste)", f"{resultado['perda_teste_final']:.4f}", f"Tempo: {resultado['duracao_s']:.2f} s"),
    ]
    ax_kpi = fig.add_axes([0.06, 0.785, 0.88, 0.085])
    ax_kpi.set_axis_off()
    tbl_kpi = ax_kpi.table(
        cellText=[
            [k[0] for k in kpis],
            [k[1] for k in kpis],
            [k[2] for k in kpis],
        ],
        loc="center",
        cellLoc="center",
    )
    tbl_kpi.scale(1, 1.55)
    tbl_kpi.auto_set_font_size(False)
    for (r, c), cell in tbl_kpi.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#f1f5f9")
            cell.set_text_props(fontsize=8.5, weight="bold", color="#475569")
        elif r == 1:
            cell.set_facecolor("#eff6ff" if c == 1 else "#ffffff")
            cell.set_text_props(fontsize=13, weight="bold", color="#1d4ed8" if c == 1 else "#0f172a")
        else:
            cell.set_facecolor("#ffffff")
            cell.set_text_props(fontsize=8, color="#64748b")

    # Configuracao e Hiperparametros
    fig.text(0.06, 0.752, "2. Configuração e Hiperparâmetros", fontsize=11.5, fontweight="bold", color="#0f172a")
    arq_atual = (
        resultado["historico_treinos"][-1]["arquitetura"]
        if resultado.get("historico_treinos")
        else "-"
    )
    dados_cfg = [
        ["Modelo", str(resultado["modelo_nome"]), "Base de dados", str(resultado["base_nome"])],
        ["Ativação", str(resultado["ativacao_nome"]), "Arquitetura", str(arq_atual)],
        ["Taxa de aprendizado (η)", str(resultado["lr"]), "Épocas", str(resultado["epocas"])],
        ["Tamanho do lote", str(resultado["batch_size"]), "Proporção de teste", f"{resultado['test_size'] * 100:.0f}%"],
        ["Atributos / Classes", f"{resultado['n_features']} / {resultado['n_classes']}", "Seed", str(resultado["seed"])],
    ]
    ax_cfg = fig.add_axes([0.06, 0.565, 0.88, 0.175])
    ax_cfg.set_axis_off()
    tbl_cfg = ax_cfg.table(
        cellText=dados_cfg,
        colLabels=["Parâmetro", "Valor", "Parâmetro", "Valor"],
        loc="center",
        cellLoc="left",
        colWidths=[0.24, 0.26, 0.24, 0.26],
    )
    tbl_cfg.scale(1, 1.45)
    _estilizar_tabela(tbl_cfg, fonte=8.5)

    # Resumo Inicial x Final x Delta
    resumo = resultado.get("resumo_parametros") or []
    if resumo:
        fig.text(
            0.06,
            0.532,
            f"3. Resumo de Parâmetros — {resultado.get('rotulo_alvo', '')}",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
        )
        linhas_res = [
            [
                str(r["parametro"]),
                f"{r['inicial']:+.4f}",
                f"{r['final']:+.4f}",
                f"{r['delta']:+.4f}",
            ]
            for r in resumo[:12]
        ]
        altura_res = min(0.42, 0.045 + 0.03 * len(linhas_res))
        ax_res = fig.add_axes([0.06, 0.515 - altura_res, 0.88, altura_res])
        ax_res.set_axis_off()
        tbl_res = ax_res.table(
            cellText=linhas_res,
            colLabels=["Parâmetro", "Inicial (Época 0)", "Final", "Δ Total"],
            loc="upper center",
            cellLoc="right",
            colWidths=[0.34, 0.22, 0.22, 0.22],
        )
        tbl_res.scale(1, 1.35)
        _estilizar_tabela(tbl_res, fonte=8.2)
        for (r, c), cell in tbl_res.get_celld().items():
            if r > 0 and c == 0:
                cell.set_text_props(ha="left", weight="bold", color="#0f172a")

    return fig


def _pagina_dois_graficos(
    titulo_1: str,
    img_1: np.ndarray | None,
    titulo_2: str,
    img_2: np.ndarray | None,
) -> Figure:
    fig = _nova_pagina()
    if img_1 is not None:
        fig.text(0.06, 0.935, titulo_1, fontsize=11.5, fontweight="bold", color="#0f172a")
        ax1 = fig.add_axes([0.05, 0.51, 0.90, 0.41])
        ax1.imshow(img_1)
        ax1.set_axis_off()
    if img_2 is not None:
        fig.text(0.06, 0.475, titulo_2, fontsize=11.5, fontweight="bold", color="#0f172a")
        ax2 = fig.add_axes([0.05, 0.06, 0.90, 0.40])
        ax2.imshow(img_2)
        ax2.set_axis_off()
    return fig


def _pagina_visualizacao_especifica(resultado: dict[str, Any]) -> Figure | None:
    img_esp = None
    titulo_esp = ""
    if resultado.get("img_fronteira"):
        img_esp = _decodificar_data_uri(resultado["img_fronteira"])
        titulo_esp = "Fronteira de Decisão (Perceptron)"
    elif resultado.get("img_mapa_calor"):
        img_esp = _decodificar_data_uri(resultado["img_mapa_calor"])
        titulo_esp = "Mapa de Calor dos Pesos do MLP (1ª Camada Oculta)"
    elif resultado.get("img_filtros"):
        img_esp = _decodificar_data_uri(resultado["img_filtros"])
        titulo_esp = "Filtros (Kernels) da CNN — Antes e Depois do Treino"

    aud = resultado.get("auditoria_alvo")
    if img_esp is None and not aud:
        return None

    fig = _nova_pagina()
    if img_esp is not None:
        fig.text(0.06, 0.935, titulo_esp, fontsize=11.5, fontweight="bold", color="#0f172a")
        altura = 0.44 if aud else 0.78
        y0 = 0.47 if aud else 0.12
        ax = fig.add_axes([0.05, y0, 0.90, altura])
        ax.imshow(img_esp)
        ax.set_axis_off()

    if aud:
        fig.text(
            0.06,
            0.425,
            f"Auditoria da 1ª Atualização — Neurônio {aud['neuronio_num']}",
            fontsize=11,
            fontweight="bold",
            color="#0f172a",
        )
        linhas_aud = [
            ["Amostra (lote)", f"índice {aud['indice_amostra']} (tam. lote = {aud['tamanho_lote']})"],
            ["x (padronizado)", str([round(v, 4) for v in aud["x"][:8]])],
            ["Alvo (t) | Soma (z)", f"t = {aud['t']:.4f}  |  z = {aud['z']:+.4f}"],
            ["Saída (y) | Derivada f'(z)", f"y = {aud['y']:.4f}  |  f'(z) = {aud['deriv']:.4f}"],
            ["Erro (t − y)", f"{aud['erro']:+.4f}"],
            ["Δw | Δb", f"{[round(v, 4) for v in aud['dw'][:6]]}  |  Δb = {aud['db']:+.4f}"],
        ]
        ax_aud = fig.add_axes([0.06, 0.08, 0.88, 0.32])
        ax_aud.set_axis_off()
        tbl_aud = ax_aud.table(
            cellText=linhas_aud,
            colLabels=["Etapa", "Valores"],
            loc="upper center",
            cellLoc="left",
            colWidths=[0.28, 0.72],
        )
        tbl_aud.scale(1, 1.5)
        _estilizar_tabela(tbl_aud, fonte=8.0)

    return fig


def _pagina_historico_e_epocas(resultado: dict[str, Any]) -> Figure:
    fig = _nova_pagina()
    historico = resultado.get("historico_treinos") or []

    fig.text(
        0.06,
        0.935,
        f"Histórico de Treinos — {resultado['modelo_nome']} ({resultado['base_nome']})",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
    )

    if historico:
        linhas_hist = []
        for idx, item in enumerate(historico[-15:], start=1):
            linhas_hist.append(
                [
                    str(idx),
                    str(item["ativacao_nome"]),
                    str(item["arquitetura"]),
                    str(item["lr"]),
                    str(item["epocas"]),
                    str(item["batch_size"]),
                    f"{item['acc_treino_pct']:.1f}%",
                    f"{item['acc_teste_pct']:.1f}%",
                    f"{item['perda_final']:.4f}",
                    f"{item['perda_teste_final']:.4f}",
                    f"{item['duracao_s']:.2f}s",
                    str(item["seed"]),
                ]
            )
        altura_h = min(0.42, 0.05 + 0.025 * len(linhas_hist))
        ax_h = fig.add_axes([0.04, 0.91 - altura_h, 0.92, altura_h])
        ax_h.set_axis_off()
        tbl_h = ax_h.table(
            cellText=linhas_hist,
            colLabels=[
                "#",
                "Ativação",
                "Arq.",
                "η",
                "Ép.",
                "Lote",
                "Acc Tr",
                "Acc Te",
                "Perda Tr",
                "Perda Te",
                "Tempo",
                "Seed",
            ],
            loc="upper center",
            cellLoc="right",
        )
        tbl_h.scale(1, 1.3)
        _estilizar_tabela(tbl_h, destacar_ultima_linha=True, fonte=7.2)
        for (r, c), cell in tbl_h.get_celld().items():
            if r > 0 and c in (1, 2):
                cell.set_text_props(ha="left")
        y_prox = 0.87 - altura_h
    else:
        fig.text(0.06, 0.89, "Nenhum histórico registrado.", fontsize=9, color="#64748b")
        y_prox = 0.84

    # Tabela de evolucao por epoca (amostra)
    linhas_ep = resultado.get("linhas_tabela") or []
    cols_ep = resultado.get("colunas_tabela") or []
    if linhas_ep and cols_ep and y_prox > 0.25:
        fig.text(
            0.06,
            y_prox,
            f"Evolução de Pesos e Bias por Época ({resultado.get('rotulo_alvo', '')})",
            fontsize=11,
            fontweight="bold",
            color="#0f172a",
        )
        cols_lim = cols_ep[:6]
        body_ep = []
        for row in linhas_ep[:12]:
            pesos_fmt = [f"{v:+.4f}" for v in row["pesos"][: len(cols_lim)]]
            body_ep.append(
                [str(row["epoca"]), *pesos_fmt, f"{row['bias']:+.4f}"]
            )
        headers_ep = ["Época", *cols_lim, "Bias"]
        altura_ep = min(y_prox - 0.08, 0.05 + 0.025 * len(body_ep))
        ax_ep = fig.add_axes([0.04, y_prox - 0.02 - altura_ep, 0.92, altura_ep])
        ax_ep.set_axis_off()
        tbl_ep = ax_ep.table(
            cellText=body_ep,
            colLabels=headers_ep,
            loc="upper center",
            cellLoc="right",
        )
        tbl_ep.scale(1, 1.25)
        _estilizar_tabela(tbl_ep, fonte=7.2)

    return fig


def gerar_relatorio_pdf(resultado: dict[str, Any]) -> bytes:
    """Gera um relatorio PDF em memoria com resumo, graficos e historico do modelo."""
    gerado_em = datetime.now().strftime("%d/%m/%Y %H:%M")
    paginas: list[Figure] = []

    paginas.append(_pagina_resumo(resultado, gerado_em))

    img_perda = _decodificar_data_uri(resultado.get("img_perda_acc"))
    img_matriz = _decodificar_data_uri(resultado.get("img_matriz"))
    if img_perda is not None or img_matriz is not None:
        paginas.append(
            _pagina_dois_graficos(
                "Curvas de Perda e Acurácia",
                img_perda,
                "Matriz de Confusão (Conjunto de Teste)",
                img_matriz,
            )
        )

    img_evol = _decodificar_data_uri(resultado.get("img_evolucao"))
    img_normas = _decodificar_data_uri(resultado.get("img_normas"))
    if img_evol is not None or img_normas is not None:
        paginas.append(
            _pagina_dois_graficos(
                f"Trajetória dos Pesos e Bias — {resultado.get('rotulo_alvo', '')}",
                img_evol,
                "Norma L2 da Variação dos Pesos por Camada",
                img_normas,
            )
        )

    pag_esp = _pagina_visualizacao_especifica(resultado)
    if pag_esp is not None:
        paginas.append(pag_esp)

    paginas.append(_pagina_historico_e_epocas(resultado))

    total = len(paginas)
    titulo_rodape = f"{resultado['modelo_nome']} · {resultado['base_nome']}"
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for idx, fig in enumerate(paginas, start=1):
            _rodape(fig, idx, total, titulo_rodape)
            pdf.savefig(fig, facecolor="#ffffff")
            plt.close(fig)

    buf.seek(0)
    return buf.getvalue()
