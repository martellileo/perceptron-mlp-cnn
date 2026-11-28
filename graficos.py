"""Geracao de graficos Matplotlib convertidos para base64 (uso em Flask)."""

from __future__ import annotations

import base64
import io
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

CORES_LINHA = [
    "#1f3864",
    "#e67e22",
    "#2e8b57",
    "#c0392b",
    "#8e44ad",
    "#16a085",
    "#d35400",
    "#2980b9",
]


def fig_para_base64(fig: plt.Figure) -> str:
    """Converte uma figura Matplotlib em Data URI PNG base64 e fecha a figura."""
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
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
    """Gera graficos lado a lado de perda e acuracia por epoca."""
    epocas = np.arange(1, len(perdas_treino) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))

    ax1.plot(epocas, perdas_treino, label="Treino", color="#1f3864", lw=2)
    ax1.plot(epocas, perdas_teste, label="Teste", color="#c0392b", lw=2, ls="--")
    ax1.set_title("Perda por epoca")
    ax1.set_xlabel("Epoca")
    ax1.set_ylabel("Perda")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(
        epocas,
        np.asarray(acc_treino) * 100.0,
        label="Treino",
        color="#1f3864",
        lw=2,
    )
    ax2.plot(
        epocas,
        np.asarray(acc_teste) * 100.0,
        label="Teste",
        color="#2e8b57",
        lw=2,
        ls="--",
    )
    ax2.set_title("Acuracia por epoca")
    ax2.set_xlabel("Epoca")
    ax2.set_ylabel("Acuracia (%)")
    ax2.set_ylim(-2, 105)
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    return fig_para_base64(fig)


def grafico_matriz_confusao(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> str:
    """Gera a matriz de confusao do conjunto de teste."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    lado = max(4.8, min(8.0, 3.6 + 0.45 * len(class_names)))
    fig, ax = plt.subplots(figsize=(lado + 0.8, lado))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Classe real",
        xlabel="Classe prevista",
        title="Matriz de confusao (Teste)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    limiar = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cor_txt = "white" if cm[i, j] > limiar else "#111827"
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color=cor_txt,
                fontsize=9 if len(class_names) > 6 else 10,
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
    """Plota a trajetoria dos pesos e do bias de um neuronio/filtro da epoca 0 ate a ultima."""
    W_hist = np.asarray(historico_w_neuronio, dtype=float)
    b_hist = np.asarray(historico_b_neuronio, dtype=float)
    epocas = np.arange(len(W_hist))

    n_pesos = min(W_hist.shape[1], max_pesos)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))

    for i in range(n_pesos):
        rotulo = f"w[{nomes_pesos[i]}]" if i < len(nomes_pesos) else f"w{i + 1}"
        ax.plot(
            epocas,
            W_hist[:, i],
            label=rotulo,
            color=CORES_LINHA[i % len(CORES_LINHA)],
            lw=2.0,
        )

    ax.plot(
        epocas,
        b_hist,
        label="bias",
        color="#111827",
        lw=2.2,
        ls="--",
    )

    sufixo = (
        f" (exibindo {n_pesos} de {W_hist.shape[1]} pesos)"
        if W_hist.shape[1] > max_pesos
        else ""
    )
    ax.set_title(f"{titulo}{sufixo}")
    ax.set_xlabel("Epoca (0 = valores iniciais)")
    ax.set_ylabel("Valor do parametro")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2 if n_pesos > 4 else 1, fontsize=8.5, loc="best")

    fig.tight_layout()
    return fig_para_base64(fig)


def grafico_norma_variacao(normas_por_camada: dict[str, Sequence[float]]) -> str:
    """Plota ||W(t) - W(t-1)||_2 por epoca para cada camada da rede."""
    fig, ax = plt.subplots(figsize=(8.8, 3.8))

    for idx, (nome_camada, valores) in enumerate(normas_por_camada.items()):
        epocas = np.arange(1, len(valores) + 1)
        ax.plot(
            epocas,
            valores,
            label=nome_camada,
            color=CORES_LINHA[idx % len(CORES_LINHA)],
            lw=2.0,
            marker="o" if len(valores) <= 30 else None,
            markersize=3.5,
        )

    ax.set_title("Norma L2 da variacao dos pesos por epoca (||ΔW||)")
    ax.set_xlabel("Epoca")
    ax.set_ylabel("||W(t) - W(t-1)||2")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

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
) -> str:
    """Desenha os pontos de treino nos 2 atributos escolhidos e a reta em epocas selecionadas."""
    fig, ax = plt.subplots(figsize=(8.4, 5.2))

    x_vals = X_train[:, feat_x]
    y_vals = X_train[:, feat_y]

    for cls_idx, cls_nome in enumerate(class_names):
        mask = y_train == cls_idx
        ax.scatter(
            x_vals[mask],
            y_vals[mask],
            label=f"Classe: {cls_nome}",
            color=CORES_LINHA[cls_idx % len(CORES_LINHA)],
            alpha=0.82,
            edgecolors="white",
            linewidth=0.6,
            s=48,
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
    estilos = [":", "-.", "--", "-"]
    cores_reta = ["#7f8c8d", "#e67e22", "#8e44ad", "#111827"]
    xs_grid = np.linspace(xlim[0], xlim[1], 200)

    for k, ep in enumerate(epocas_desenho):
        W_ep = historico_W[ep]
        b_ep = historico_b[ep]
        wx = float(W_ep[neuronio_idx, feat_x])
        wy = float(W_ep[neuronio_idx, feat_y])
        b = float(b_ep[neuronio_idx])

        rotulo = f"Epoca {ep} (inicial)" if ep == 0 else (
            f"Epoca {ep} (final)" if ep == total_epocas else f"Epoca {ep}"
        )
        cor = cores_reta[-1] if ep == total_epocas else cores_reta[k % (len(cores_reta) - 1)]
        ls = estilos[-1] if ep == total_epocas else estilos[k % (len(estilos) - 1)]
        lw = 2.4 if ep == total_epocas else 1.7

        if abs(wy) >= 1e-8:
            ys_reta = -(wx * xs_grid + b) / wy
            ax.plot(xs_grid, ys_reta, linestyle=ls, color=cor, lw=lw, label=rotulo, zorder=4)
        elif abs(wx) >= 1e-8:
            x_vert = -b / wx
            ax.axvline(x=x_vert, linestyle=ls, color=cor, lw=lw, label=rotulo, zorder=4)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(f"{feature_names[feat_x]} (padronizado)")
    ax.set_ylabel(f"{feature_names[feat_y]} (padronizado)")

    subtitulo_proj = (
        " (demais atributos na media = 0)" if X_train.shape[1] > 2 else ""
    )
    alvo_neuronio = (
        f"Neuronio {neuronio_idx + 1} (classe {class_names[neuronio_idx]})"
        if len(class_names) > 2
        else "Neuronio unico (saida)"
    )
    ax.set_title(f"Fronteira de decisao - {alvo_neuronio}{subtitulo_proj}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.2, ncol=2, loc="best")

    fig.tight_layout()
    return fig_para_base64(fig)


def grafico_mapa_calor_pesos(
    W_inicial: np.ndarray,
    W_final: np.ndarray,
    titulo_camada: str = "1a camada oculta",
) -> str:
    """Gera mapa de calor comparando pesos iniciais, finais e variacao (Delta) no MLP."""
    W_ini = np.asarray(W_inicial, dtype=float)
    W_fin = np.asarray(W_final, dtype=float)
    W_delta = W_fin - W_ini

    lim_if = max(float(np.abs(W_ini).max()), float(np.abs(W_fin).max()), 1e-6)
    lim_d = max(float(np.abs(W_delta).max()), 1e-6)

    fig, eixos = plt.subplots(1, 3, figsize=(12.5, 4.2))
    paineis = [
        (eixos[0], W_ini, f"Pesos Iniciais (Epoca 0)\n{titulo_camada}", -lim_if, lim_if),
        (eixos[1], W_fin, f"Pesos Finais (Ultima Epoca)\n{titulo_camada}", -lim_if, lim_if),
        (eixos[2], W_delta, f"Variacao (ΔW = Final − Inicial)\n{titulo_camada}", -lim_d, lim_d),
    ]

    for ax, matriz, titulo, vmin, vmax in paineis:
        im = ax.imshow(matriz, aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(titulo, fontsize=9.5)
        ax.set_xlabel("Atributo de entrada")
        ax.set_ylabel("Neuronio")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig_para_base64(fig)


def grafico_filtros_cnn(
    kernels_iniciais: np.ndarray,
    kernels_finais: np.ndarray,
) -> str:
    """Exibe os filtros (kernels) da CNN antes (epoca 0), depois do treino e a variacao."""
    k_ini = np.asarray(kernels_iniciais, dtype=float)
    k_fin = np.asarray(kernels_finais, dtype=float)
    k_delta = k_fin - k_ini
    n_filtros = k_ini.shape[0]

    lim_if = max(float(np.abs(k_ini).max()), float(np.abs(k_fin).max()), 1e-6)
    lim_d = max(float(np.abs(k_delta).max()), 1e-6)

    largura = max(7.0, min(14.0, n_filtros * 1.45))
    fig, eixos = plt.subplots(3, n_filtros, figsize=(largura, 5.4), squeeze=False)

    linhas = [
        ("Inicial (Ep. 0)", k_ini, -lim_if, lim_if),
        ("Final", k_fin, -lim_if, lim_if),
        ("Variacao (Δ)", k_delta, -lim_d, lim_d),
    ]

    for row_idx, (rotulo_linha, dados_linha, vmin, vmax) in enumerate(linhas):
        for col_idx in range(n_filtros):
            ax = eixos[row_idx, col_idx]
            ax.imshow(dados_linha[col_idx], cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(f"Filtro {col_idx + 1}", fontsize=9)
            if col_idx == 0:
                ax.set_ylabel(rotulo_linha, fontsize=9, fontweight="bold")

    fig.suptitle(
        "Filtros (Kernels) da CNN: Antes vs Depois do Treino (azul = negativo, vermelho = positivo)",
        fontsize=10.5,
    )
    fig.tight_layout()
    return fig_para_base64(fig)
