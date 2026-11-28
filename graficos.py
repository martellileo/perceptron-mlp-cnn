"""Geração de gráficos Matplotlib convertidos para base64 (uso em Flask)."""

from __future__ import annotations

import base64
import io
import re
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
from sklearn.metrics import confusion_matrix

# Paleta harmonizada com a interface web
COR_PRIMARIA = "#1e3a5f"
COR_TEAL = "#0f766e"
COR_AMBAR = "#d97706"
COR_VERMELHO = "#be123c"
COR_VIOLETA = "#6d28d9"
COR_AZUL = "#2563eb"
COR_TEXTO = "#0f172a"
COR_LABEL = "#475569"
COR_BORDA = "#cbd5e1"
COR_GRID = "#e2e8f0"
COR_FUNDO = "#ffffff"

CORES_LINHA = [
    COR_PRIMARIA,
    COR_TEAL,
    COR_AMBAR,
    COR_VERMELHO,
    COR_VIOLETA,
    COR_AZUL,
    "#0891b2",
    "#ea580c",
]

# Colormap limpo alinhado à cor primária para a matriz de confusão
CMAP_CONFUSAO = LinearSegmentedColormap.from_list(
    "neurolab_navy",
    ["#f8fafc", "#e0ecff", "#93c5fd", "#2563eb", COR_PRIMARIA],
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "axes.facecolor": COR_FUNDO,
        "figure.facecolor": COR_FUNDO,
        "text.color": COR_TEXTO,
        "axes.labelcolor": COR_LABEL,
        "xtick.color": COR_LABEL,
        "ytick.color": COR_LABEL,
        "axes.edgecolor": COR_BORDA,
        "axes.linewidth": 0.9,
    }
)

_SUBSTITUICOES_ACENTO = [
    (r"\bparametros\b", "parâmetros"),
    (r"\bparametro\b", "parâmetro"),
    (r"\bepocas\b", "épocas"),
    (r"\bepoca\b", "época"),
    (r"\bNeuronio\b", "Neurônio"),
    (r"\bneuronio\b", "neurônio"),
    (r"\bsaida\b", "saída"),
    (r"\bbinaria\b", "binária"),
    (r"\b1a\b", "1ª"),
    (r"\bvariacao\b", "variação"),
    (r"\bdecisao\b", "decisão"),
    (r"\bconfusao\b", "confusão"),
    (r"\bacuracia\b", "acurácia"),
]


def _normalizar_portugues(texto: str) -> str:
    """Aplica acentuação correta em termos comuns vindos de rótulos legados."""
    resultado = texto
    for padrao, substituto in _SUBSTITUICOES_ACENTO:
        resultado = re.sub(padrao, substituto, resultado)
    return resultado


def _aplicar_estilo_eixo(
    ax: plt.Axes,
    *,
    grid: bool = True,
    grid_axis: str = "both",
    remover_bordas_sup_dir: bool = True,
) -> None:
    """Aplica acabamento consistente aos eixos Matplotlib."""
    ax.set_facecolor(COR_FUNDO)
    if remover_bordas_sup_dir:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        ax.spines["top"].set_color(COR_BORDA)
        ax.spines["top"].set_linewidth(0.85)
        ax.spines["right"].set_color(COR_BORDA)
        ax.spines["right"].set_linewidth(0.85)

    ax.spines["left"].set_color(COR_BORDA)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_color(COR_BORDA)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.tick_params(
        axis="both",
        which="major",
        colors=COR_LABEL,
        labelsize=9.0,
        length=3.5,
        width=0.8,
        pad=4,
    )

    if grid:
        ax.set_axisbelow(True)
        ax.grid(
            True,
            axis=grid_axis,
            linestyle="--",
            linewidth=0.75,
            color=COR_GRID,
            alpha=0.95,
        )
    else:
        ax.grid(False)


def _estilizar_rotulos(
    ax: plt.Axes,
    titulo: str,
    xlabel: str | None = None,
    ylabel: str | None = None,
    *,
    title_size: float = 11.0,
    pad: float = 10.0,
) -> None:
    """Define título e rótulos dos eixos com hierarquia tipográfica consistente."""
    ax.set_title(
        titulo,
        fontsize=title_size,
        fontweight="bold",
        color=COR_TEXTO,
        pad=pad,
    )
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=9.5, color=COR_LABEL, labelpad=6)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=9.5, color=COR_LABEL, labelpad=6)


def _estilizar_colorbar(cbar) -> None:
    """Deixa a barra de cores discreta e harmonizada com o tema."""
    cbar.outline.set_edgecolor(COR_BORDA)
    cbar.outline.set_linewidth(0.8)
    cbar.ax.tick_params(colors=COR_LABEL, labelsize=8.5, length=3, width=0.7)


def fig_para_base64(fig: plt.Figure) -> str:
    """Converte uma figura Matplotlib em Data URI PNG base64 e fecha a figura."""
    buf = io.BytesIO()
    try:
        fig.patch.set_facecolor(COR_FUNDO)
        fig.savefig(
            buf,
            format="png",
            dpi=150,
            bbox_inches="tight",
            facecolor=COR_FUNDO,
        )
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    finally:
        plt.close(fig)


def grafico_perda_acuracia(
    perdas_treino: Sequence[float],
    perdas_teste: Sequence[float],
    acc_treino: Sequence[float],
    acc_teste: Sequence[float],
) -> str:
    """Gera gráficos lado a lado de perda e acurácia por época."""
    p_treino = np.asarray(perdas_treino, dtype=float)
    p_teste = np.asarray(perdas_teste, dtype=float)
    a_treino = np.asarray(acc_treino, dtype=float) * 100.0
    a_teste = np.asarray(acc_teste, dtype=float) * 100.0
    epocas = np.arange(1, len(p_treino) + 1)

    poucas_epocas = len(epocas) <= 25
    marker_kw = (
        {
            "marker": "o",
            "markersize": 4.2 if len(epocas) <= 12 else 3.4,
            "markeredgecolor": COR_FUNDO,
            "markeredgewidth": 0.65,
        }
        if poucas_epocas
        else {}
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Painel 1: Perda por época
    ax1.plot(epocas, p_treino, label="Treino", color=COR_PRIMARIA, lw=2.2, zorder=3, **marker_kw)
    ax1.plot(epocas, p_teste, label="Teste", color=COR_VERMELHO, lw=2.0, ls="--", zorder=3, **marker_kw)

    if len(epocas) > 1:
        p_min = float(min(p_treino.min(), p_teste.min()))
        p_max = float(max(p_treino.max(), p_teste.max()))
        margem = max(0.04 * (p_max - p_min), 1e-4)
        base_perda = max(0.0, p_min - margem) if p_min >= 0.0 else p_min - margem
        ax1.fill_between(epocas, base_perda, p_treino, color=COR_PRIMARIA, alpha=0.07, zorder=2)
        ax1.fill_between(epocas, base_perda, p_teste, color=COR_VERMELHO, alpha=0.045, zorder=2)
        ax1.set_ylim(bottom=base_perda, top=p_max + margem * 1.4)

    _aplicar_estilo_eixo(ax1, grid=True)
    _estilizar_rotulos(ax1, "Perda por época", xlabel="Época", ylabel="Perda", pad=10)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(frameon=False, fontsize=9.0, loc="best")

    # Painel 2: Acurácia por época
    ax2.plot(epocas, a_treino, label="Treino", color=COR_PRIMARIA, lw=2.2, zorder=3, **marker_kw)
    ax2.plot(epocas, a_teste, label="Teste", color=COR_TEAL, lw=2.0, ls="--", zorder=3, **marker_kw)

    if len(epocas) > 1:
        ax2.fill_between(epocas, 0.0, a_treino, color=COR_PRIMARIA, alpha=0.07, zorder=2)
        ax2.fill_between(epocas, 0.0, a_teste, color=COR_TEAL, alpha=0.055, zorder=2)

    _aplicar_estilo_eixo(ax2, grid=True)
    _estilizar_rotulos(ax2, "Acurácia por época", xlabel="Época", ylabel="Acurácia (%)", pad=10)
    ax2.set_ylim(-2, 105)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.legend(frameon=False, fontsize=9.0, loc="best")

    fig.tight_layout(w_pad=2.8)
    return fig_para_base64(fig)


def grafico_matriz_confusao(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> str:
    """Gera a matriz de confusão do conjunto de teste."""
    n_classes = len(class_names)
    labels = list(range(n_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    lado = max(4.8, min(8.0, 3.6 + 0.45 * n_classes))
    fig, ax = plt.subplots(figsize=(lado + 0.9, lado))
    im = ax.imshow(cm, interpolation="nearest", cmap=CMAP_CONFUSAO, aspect="equal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.04, shrink=0.88)
    cbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _estilizar_colorbar(cbar)

    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    # Divisórias sutis entre células
    ax.set_xticks(np.arange(-0.5, n_classes, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_classes, 1), minor=True)
    ax.grid(which="minor", color=COR_FUNDO, linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    _aplicar_estilo_eixo(ax, grid=False)
    _estilizar_rotulos(
        ax,
        "Matriz de confusão (Teste)",
        xlabel="Classe prevista",
        ylabel="Classe real",
        pad=12,
    )

    rotulos_curtos = all(len(str(nome)) <= 3 for nome in class_names)
    if rotulos_curtos:
        plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    else:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    limiar = cm.max() * 0.52 if cm.max() > 0 else 0.5
    tamanho_num = 9.0 if n_classes > 6 else 10.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cor_txt = COR_FUNDO if cm[i, j] > limiar else COR_TEXTO
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color=cor_txt,
                fontsize=tamanho_num,
                fontweight="bold",
            )

    fig.tight_layout()
    return fig_para_base64(fig)


def grafico_evolucao_parametros(
    historico_w_neuronio: np.ndarray,
    historico_b_neuronio: np.ndarray,
    nomes_pesos: Sequence[str],
    titulo: str,
    max_pesos: int = 8,
) -> str:
    """Plota a trajetória dos pesos e do bias de um neurônio/filtro da época 0 até a última."""
    W_hist = np.asarray(historico_w_neuronio, dtype=float)
    b_hist = np.asarray(historico_b_neuronio, dtype=float)
    epocas = np.arange(len(W_hist))

    n_pesos = min(W_hist.shape[1], max_pesos)
    fig, ax = plt.subplots(figsize=(9.8, 4.4))

    ax.axhline(0.0, color=COR_BORDA, linewidth=0.9, linestyle=":", zorder=1)

    poucas_epocas = len(epocas) <= 20
    marker_kw = (
        {
            "marker": "o",
            "markersize": 3.4,
            "markeredgecolor": COR_FUNDO,
            "markeredgewidth": 0.5,
        }
        if poucas_epocas
        else {}
    )

    for i in range(n_pesos):
        rotulo = f"w[{nomes_pesos[i]}]" if i < len(nomes_pesos) else f"w{i + 1}"
        ax.plot(
            epocas,
            W_hist[:, i],
            label=rotulo,
            color=CORES_LINHA[i % len(CORES_LINHA)],
            lw=2.0,
            alpha=0.95,
            zorder=3,
            **marker_kw,
        )

    ax.plot(
        epocas,
        b_hist,
        label="bias",
        color=COR_TEXTO,
        lw=2.3,
        ls="--",
        zorder=4,
    )

    titulo_limpo = _normalizar_portugues(titulo)
    sufixo = (
        f" (exibindo {n_pesos} de {W_hist.shape[1]} pesos)"
        if W_hist.shape[1] > max_pesos
        else ""
    )

    _aplicar_estilo_eixo(ax, grid=True)
    _estilizar_rotulos(
        ax,
        f"{titulo_limpo}{sufixo}",
        xlabel="Época (0 = valores iniciais)",
        ylabel="Valor do parâmetro",
        title_size=10.8,
        pad=10,
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(
        frameon=False,
        fontsize=8.6,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )

    fig.tight_layout()
    return fig_para_base64(fig)


def grafico_norma_variacao(normas_por_camada: dict[str, Sequence[float]]) -> str:
    """Plota ||W(t) - W(t-1)||_2 por época para cada camada da rede."""
    fig, ax = plt.subplots(figsize=(9.2, 4.0))

    n_camadas = len(normas_por_camada)
    for idx, (nome_camada, valores) in enumerate(normas_por_camada.items()):
        vals = np.asarray(valores, dtype=float)
        epocas = np.arange(1, len(vals) + 1)
        cor = CORES_LINHA[idx % len(CORES_LINHA)]
        poucas_epocas = len(vals) <= 30

        ax.plot(
            epocas,
            vals,
            label=_normalizar_portugues(nome_camada),
            color=cor,
            lw=2.1,
            marker="o" if poucas_epocas else None,
            markersize=3.8,
            markeredgecolor=COR_FUNDO,
            markeredgewidth=0.6,
            zorder=3,
        )
        if n_camadas == 1 and len(vals) > 1:
            ax.fill_between(epocas, 0.0, vals, color=cor, alpha=0.07, zorder=2)

    _aplicar_estilo_eixo(ax, grid=True)
    _estilizar_rotulos(
        ax,
        "Norma L2 da variação dos pesos por época (||ΔW||)",
        xlabel="Época",
        ylabel=r"$\|W(t) - W(t-1)\|_2$",
        pad=10,
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=9.0, loc="best")

    fig.tight_layout()
    return fig_para_base64(fig)


def grafico_fronteira_decisao(
    X_train: np.ndarray,
    y_train: np.ndarray,
    historico_W: Sequence[np.ndarray],
    historico_b: Sequence[np.ndarray],
    feat_x: int,
    feat_y: int,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    neuronio_idx: int = 0,
    escala_rotulo: str = "padronizado",
) -> str:
    """Desenha os pontos de treino nos 2 atributos escolhidos e a reta em épocas selecionadas."""
    fig, ax = plt.subplots(figsize=(9.0, 5.2))

    x_vals = X_train[:, feat_x]
    y_vals = X_train[:, feat_y]
    medias = X_train.mean(axis=0)

    for cls_idx, cls_nome in enumerate(class_names):
        mask = y_train == cls_idx
        ax.scatter(
            x_vals[mask],
            y_vals[mask],
            label=f"Classe: {cls_nome}",
            color=CORES_LINHA[cls_idx % len(CORES_LINHA)],
            alpha=0.84,
            edgecolors=COR_FUNDO,
            linewidth=0.8,
            s=56,
            zorder=3,
        )

    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    y_min, y_max = float(y_vals.min()), float(y_vals.max())
    dx = max(0.4, (x_max - x_min) * 0.12)
    dy = max(0.4, (y_max - y_min) * 0.12)
    xlim = (x_min - dx, x_max + dx)
    ylim = (y_min - dy, y_max + dy)

    total_epocas = len(historico_W) - 1
    epocas_desenho = sorted({e for e in [0, 1, 5, total_epocas] if 0 <= e <= total_epocas})
    estilos_intermediarios = [":", "-.", "--"]
    cores_intermediarias = ["#64748b", COR_AMBAR, COR_VIOLETA]
    xs_grid = np.linspace(xlim[0], xlim[1], 240)

    for k, ep in enumerate(epocas_desenho):
        W_ep = historico_W[ep]
        b_ep = historico_b[ep]
        wx = float(W_ep[neuronio_idx, feat_x])
        wy = float(W_ep[neuronio_idx, feat_y])
        b = float(b_ep[neuronio_idx])
        offset_outros = float(
            np.dot(W_ep[neuronio_idx], medias) - wx * medias[feat_x] - wy * medias[feat_y]
        )
        b_proj = b + offset_outros

        eh_final = ep == total_epocas
        rotulo = (
            f"Época {ep} (inicial)"
            if ep == 0
            else (f"Época {ep} (final)" if eh_final else f"Época {ep}")
        )
        cor = COR_TEXTO if eh_final else cores_intermediarias[k % len(cores_intermediarias)]
        ls = "-" if eh_final else estilos_intermediarios[k % len(estilos_intermediarios)]
        lw = 2.6 if eh_final else 1.75
        alpha_reta = 0.96 if eh_final else 0.88
        z_reta = 5 if eh_final else 4

        if abs(wy) >= 1e-8:
            ys_reta = -(wx * xs_grid + b_proj) / wy
            ax.plot(
                xs_grid,
                ys_reta,
                linestyle=ls,
                color=cor,
                lw=lw,
                alpha=alpha_reta,
                label=rotulo,
                zorder=z_reta,
            )
        elif abs(wx) >= 1e-8:
            x_vert = -b_proj / wx
            ax.axvline(
                x=x_vert,
                linestyle=ls,
                color=cor,
                lw=lw,
                alpha=alpha_reta,
                label=rotulo,
                zorder=z_reta,
            )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if X_train.shape[1] > 2:
        subtitulo_proj = (
            " (demais atributos na média = 0)"
            if escala_rotulo == "padronizado"
            else " (demais pixels na média do treino)"
        )
    else:
        subtitulo_proj = ""
    alvo_neuronio = (
        f"Neurônio {neuronio_idx + 1} (classe {class_names[neuronio_idx]})"
        if len(class_names) > 2
        else "Neurônio único (saída)"
    )

    _aplicar_estilo_eixo(ax, grid=True)
    _estilizar_rotulos(
        ax,
        f"Fronteira de decisão — {alvo_neuronio}{subtitulo_proj}",
        xlabel=f"{feature_names[feat_x]} ({escala_rotulo})",
        ylabel=f"{feature_names[feat_y]} ({escala_rotulo})",
        title_size=10.8,
        pad=10,
    )
    ax.legend(
        frameon=False,
        fontsize=8.6,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )

    fig.tight_layout()
    return fig_para_base64(fig)


def grafico_mapa_calor_pesos(
    W_inicial: np.ndarray,
    W_final: np.ndarray,
    titulo_camada: str = "1a camada oculta",
) -> str:
    """Gera mapa de calor comparando pesos iniciais, finais e variação (Delta) no MLP."""
    W_ini = np.asarray(W_inicial, dtype=float)
    W_fin = np.asarray(W_final, dtype=float)
    W_delta = W_fin - W_ini
    camada_fmt = _normalizar_portugues(titulo_camada)

    lim_if = max(float(np.abs(W_ini).max()), float(np.abs(W_fin).max()), 1e-6)
    lim_d = max(float(np.abs(W_delta).max()), 1e-6)

    fig, eixos = plt.subplots(1, 3, figsize=(12.6, 4.3))
    paineis = [
        (eixos[0], W_ini, f"Pesos iniciais (Época 0)\n{camada_fmt}", -lim_if, lim_if),
        (eixos[1], W_fin, f"Pesos finais (Última época)\n{camada_fmt}", -lim_if, lim_if),
        (eixos[2], W_delta, f"Variação (ΔW = Final − Inicial)\n{camada_fmt}", -lim_d, lim_d),
    ]

    for idx, (ax, matriz, titulo, vmin, vmax) in enumerate(paineis):
        im = ax.imshow(matriz, aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
        _aplicar_estilo_eixo(ax, grid=False)
        _estilizar_rotulos(
            ax,
            titulo,
            xlabel="Atributo de entrada",
            ylabel="Neurônio" if idx == 0 else None,
            title_size=10.0,
            pad=10,
        )
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _estilizar_colorbar(cbar)

    fig.tight_layout(w_pad=2.2)
    return fig_para_base64(fig)


def grafico_filtros_cnn(
    kernels_iniciais: np.ndarray,
    kernels_finais: np.ndarray,
) -> str:
    """Exibe os filtros (kernels) da CNN antes (época 0), depois do treino e a variação."""
    k_ini = np.asarray(kernels_iniciais, dtype=float)
    k_fin = np.asarray(kernels_finais, dtype=float)
    k_delta = k_fin - k_ini
    n_filtros = k_ini.shape[0]

    lim_if = max(float(np.abs(k_ini).max()), float(np.abs(k_fin).max()), 1e-6)
    lim_d = max(float(np.abs(k_delta).max()), 1e-6)

    largura = max(7.2, min(14.0, n_filtros * 1.45 + 0.8))
    fig, eixos = plt.subplots(3, n_filtros, figsize=(largura, 5.6), squeeze=False)

    linhas = [
        ("Inicial (Ép. 0)", k_ini, -lim_if, lim_if),
        ("Final", k_fin, -lim_if, lim_if),
        ("Variação (Δ)", k_delta, -lim_d, lim_d),
    ]

    for row_idx, (rotulo_linha, dados_linha, vmin, vmax) in enumerate(linhas):
        for col_idx in range(n_filtros):
            ax = eixos[row_idx, col_idx]
            ax.imshow(
                dados_linha[col_idx],
                cmap="RdBu_r",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(COR_BORDA)
                spine.set_linewidth(0.85)
            if row_idx == 0:
                ax.set_title(
                    f"Filtro {col_idx + 1}",
                    fontsize=9.5,
                    fontweight="bold",
                    color=COR_TEXTO,
                    pad=8,
                )
            if col_idx == 0:
                ax.set_ylabel(
                    rotulo_linha,
                    fontsize=9.2,
                    fontweight="bold",
                    color=COR_LABEL,
                    labelpad=8,
                )

    fig.suptitle(
        "Filtros (Kernels) da CNN — Antes vs. Depois do Treino",
        fontsize=11.5,
        fontweight="bold",
        color=COR_TEXTO,
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        "Escala divergente: azul = negativo  •  branco = 0  •  vermelho = positivo",
        ha="center",
        va="center",
        fontsize=8.8,
        color=COR_LABEL,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    return fig_para_base64(fig)
