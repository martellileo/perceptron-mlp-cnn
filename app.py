"""Aplicacao web Flask para treinamento e analise de Perceptron, MLP e CNN."""

from __future__ import annotations

import base64
import io
import time
from typing import Any

import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from PIL import Image

from dados import (
    BASES_EMBUTIDAS,
    carregar_base,
    inspecionar_csv,
    inspecionar_zip_imagens,
    processar_imagem_unica,
)
from graficos import (
    grafico_evolucao_parametros,
    grafico_filtros_cnn,
    grafico_fronteira_decisao,
    grafico_mapa_calor_pesos,
    grafico_matriz_confusao,
    grafico_norma_variacao,
    grafico_perda_acuracia,
)
from modelos import (
    ATIVACOES_PERMITIDAS,
    LIMITE_EPOCAS,
    ROTULOS_ATIVACAO,
    selecionar_epocas_tabela,
    treinar_modelo,
)
from relatorio import gerar_relatorio_pdf

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024  # 256 MB


@app.errorhandler(413)
def arquivo_muito_grande(_err):
    msg = "O arquivo enviado ultrapassa o limite maximo permitido (256 MB)."
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "erro": msg}), 413
    return (
        render_template(
            "index.html",
            form=_config_padrao(),
            erro=msg,
            resultado=None,
            bases_meta=_metadados_bases_para_ui(),
            ativacoes_permitidas=ATIVACOES_PERMITIDAS,
            limites_epocas=LIMITE_EPOCAS,
            rotulos_ativacao=ROTULOS_ATIVACAO,
            csv_cache=CACHE_CSV,
            img_cache=CACHE_IMAGENS,
        ),
        413,
    )

# Cache em memoria da ultima base CSV enviada pelo usuario para evitar reupload a cada treino
CACHE_CSV: dict[str, Any] = {
    "bytes": None,
    "nome": None,
    "feature_names": [],
    "class_names": [],
    "n_amostras": 0,
}

# Cache em memoria da ultima base de imagens (.zip) enviada pelo usuario
CACHE_IMAGENS: dict[str, Any] = {
    "bytes": None,
    "nome": None,
    "feature_names": [],
    "class_names": [],
    "n_amostras": 0,
    "altura": 32,
    "largura": 32,
}

# Cache em memoria do ultimo modelo treinado para permitir predicoes sem re-treinar
CACHE_MODELO: dict[str, Any] = {
    "modelo": None,
    "modelo_obj": None,
    "tipo": None,
    "altura": None,
    "largura": None,
    "media": None,
    "desvio": None,
    "feature_names": [],
    "class_names": [],
}

# Historico em memoria dos treinos realizados na sessao (para comparacao por modelo e base)
HISTORICO_TREINOS: list[dict[str, Any]] = []
LIMITE_HISTORICO = 100
CACHE_RESULTADO: dict[str, Any] = {"ultimo": None}


def _resumo_arquitetura(
    modelo: str,
    num_camadas_ocultas: int,
    neuronios_ocultos: int,
    num_filtros: int,
    kernel_size: int,
) -> str:
    if modelo == "perceptron":
        return "1 camada (saída)"
    if modelo == "mlp":
        return f"{num_camadas_ocultas}×{neuronios_ocultos}"
    return f"{num_filtros} filtros ({kernel_size}×{kernel_size})"


def _metadados_bases_para_ui() -> dict[str, Any]:
    bases = {}
    for chave, info in BASES_EMBUTIDAS.items():
        bases[chave] = {
            "nome_exibicao": info["nome_exibicao"],
            "tipo": info["tipo"],
            "descricao": info["descricao"],
            "feature_names": info["feature_names"],
        }
    bases["csv"] = {
        "nome_exibicao": "Base exclusiva CSV (upload)",
        "tipo": "tabular",
        "descricao": "Envie sua base CSV propria (atributos numericos + classe na ultima coluna).",
        "feature_names": list(CACHE_CSV["feature_names"]),
    }
    bases["imagens_zip"] = {
        "nome_exibicao": "Base de imagens (.zip)",
        "tipo": "imagem",
        "descricao": "Envie um arquivo .zip com subpastas por classe contendo suas imagens (.png, .jpg, .webp). Redimensionadas para 32x32.",
        "feature_names": list(CACHE_IMAGENS["feature_names"]),
    }
    return bases


def _config_padrao() -> dict[str, Any]:
    return {
        "modelo": "perceptron",
        "base": "iris",
        "ativacao": "sigmoide",
        "lr": "0.1",
        "epocas": "50",
        "batch_size": "16",
        "test_size": "0.25",
        "seed": "42",
        "feat_x": "0",
        "feat_y": "1",
        "neuronio_idx": "0",
        "num_camadas_ocultas": "2",
        "neuronios_ocultos": "16",
        "num_filtros": "6",
        "kernel_size": "3",
        "filtro_idx": "0",
    }


def _parse_int(valor: str | None, nome: str, minimo: int | None = None, maximo: int | None = None) -> int:
    try:
        num = int(str(valor).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"O campo '{nome}' precisa ser um numero inteiro valido.") from exc
    if minimo is not None and num < minimo:
        raise ValueError(f"O campo '{nome}' deve ser maior ou igual a {minimo}.")
    if maximo is not None and num > maximo:
        raise ValueError(f"O campo '{nome}' deve ser menor ou igual a {maximo}.")
    return num


def _parse_float(valor: str | None, nome: str, minimo: float | None = None, maximo: float | None = None) -> float:
    try:
        texto = str(valor).strip().replace(",", ".")
        num = float(texto)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"O campo '{nome}' precisa ser um numero valido.") from exc
    if not np.isfinite(num):
        raise ValueError(f"O campo '{nome}' deve ser finito.")
    if minimo is not None and num < minimo:
        raise ValueError(f"O campo '{nome}' deve ser maior ou igual a {minimo}.")
    if maximo is not None and num > maximo:
        raise ValueError(f"O campo '{nome}' deve ser menor ou igual a {maximo}.")
    return num


def _montar_tabelas_parametros(
    W_hist: np.ndarray,
    b_hist: np.ndarray,
    nomes_pesos: list[str],
    epocas_totais: int,
    max_pesos_tabela: int = 8,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]], int]:
    """Monta tabela de evolucao por epoca (+ Delta) e tabela inicial x final."""
    n_pesos_total = W_hist.shape[1]
    n_exibir = min(n_pesos_total, max_pesos_tabela)
    colunas = [f"w{i + 1} ({nomes_pesos[i]})" if i < len(nomes_pesos) else f"w{i + 1}" for i in range(n_exibir)]

    epocas_sel = selecionar_epocas_tabela(epocas_totais)
    linhas_epocas: list[dict[str, Any]] = []
    for ep in epocas_sel:
        linhas_epocas.append(
            {
                "epoca": str(ep),
                "bias": float(b_hist[ep]),
                "pesos": [float(W_hist[ep, j]) for j in range(n_exibir)],
            }
        )

    linhas_epocas.append(
        {
            "epoca": "Δ total",
            "bias": float(b_hist[-1] - b_hist[0]),
            "pesos": [float(W_hist[-1, j] - W_hist[0, j]) for j in range(n_exibir)],
            "eh_delta": True,
        }
    )

    resumo_inicial_final: list[dict[str, Any]] = [
        {
            "parametro": "bias",
            "inicial": float(b_hist[0]),
            "final": float(b_hist[-1]),
            "delta": float(b_hist[-1] - b_hist[0]),
        }
    ]
    for j in range(n_exibir):
        rotulo = f"w{j + 1} ({nomes_pesos[j]})" if j < len(nomes_pesos) else f"w{j + 1}"
        resumo_inicial_final.append(
            {
                "parametro": rotulo,
                "inicial": float(W_hist[0, j]),
                "final": float(W_hist[-1, j]),
                "delta": float(W_hist[-1, j] - W_hist[0, j]),
            }
        )

    return colunas, linhas_epocas, resumo_inicial_final, n_pesos_total


@app.route("/api/csv-colunas", methods=["POST"])
def api_csv_colunas():
    """Valida um CSV enviado e devolve as colunas de atributos para a interface."""
    arquivo = request.files.get("csv_file")
    if arquivo is None or not arquivo.filename:
        return jsonify({"ok": False, "erro": "Nenhum arquivo CSV selecionado."}), 400

    conteudo = arquivo.read()
    try:
        info = inspecionar_csv(conteudo, nome_arquivo=arquivo.filename)
    except ValueError as exc:
        return jsonify({"ok": False, "erro": str(exc)}), 400

    CACHE_CSV["bytes"] = conteudo
    CACHE_CSV["nome"] = arquivo.filename
    CACHE_CSV["feature_names"] = info["feature_names"]
    CACHE_CSV["class_names"] = info["class_names"]
    CACHE_CSV["n_amostras"] = info["n_amostras"]

    return jsonify(
        {
            "ok": True,
            "nome_arquivo": arquivo.filename,
            "feature_names": info["feature_names"],
            "class_names": info["class_names"],
            "n_amostras": info["n_amostras"],
        }
    )


@app.route("/api/imagens-info", methods=["POST"])
def api_imagens_info():
    """Valida um ZIP de imagens enviado e devolve os metadados para a interface."""
    arquivo = request.files.get("zip_file")
    if arquivo is None or not arquivo.filename:
        return jsonify({"ok": False, "erro": "Nenhum arquivo ZIP selecionado."}), 400

    conteudo = arquivo.read()
    try:
        info = inspecionar_zip_imagens(conteudo, nome_arquivo=arquivo.filename)
    except ValueError as exc:
        return jsonify({"ok": False, "erro": str(exc)}), 400

    CACHE_IMAGENS["bytes"] = conteudo
    CACHE_IMAGENS["nome"] = arquivo.filename
    CACHE_IMAGENS["feature_names"] = info["feature_names"]
    CACHE_IMAGENS["class_names"] = info["class_names"]
    CACHE_IMAGENS["n_amostras"] = info["n_amostras"]
    CACHE_IMAGENS["altura"] = info["altura"]
    CACHE_IMAGENS["largura"] = info["largura"]

    return jsonify(
        {
            "ok": True,
            "nome_arquivo": arquivo.filename,
            "feature_names": info["feature_names"],
            "class_names": info["class_names"],
            "n_amostras": info["n_amostras"],
            "altura": info["altura"],
            "largura": info["largura"],
        }
    )


def _parse_linha_csv_valores(texto: str, esperado: int) -> list[float]:
    bruto = (texto or "").strip()
    if not bruto:
        raise ValueError("Informe os valores dos atributos antes de prever.")
    if ";" in bruto:
        partes = [p.strip().replace(",", ".") for p in bruto.split(";") if p.strip() != ""]
    elif "," in bruto:
        partes = [p.strip() for p in bruto.split(",") if p.strip() != ""]
    else:
        partes = [p.strip().replace(",", ".") for p in bruto.split() if p.strip() != ""]

    if len(partes) != esperado:
        raise ValueError(
            f"Quantidade de valores invalida: esperado {esperado} atributos, recebido {len(partes)}."
        )

    valores: list[float] = []
    for i, p in enumerate(partes):
        try:
            num = float(p)
        except ValueError as exc:
            raise ValueError(f"O valor #{i + 1} ('{p}') nao e um numero valido.") from exc
        if not np.isfinite(num):
            raise ValueError(f"O valor #{i + 1} deve ser um numero finito.")
        valores.append(num)
    return valores


def _preview_imagem_base64(arr_0_1: np.ndarray) -> str:
    img_u8 = np.clip(arr_0_1 * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(img_u8, mode="L").resize((96, 96), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@app.route("/api/prever", methods=["POST"])
def api_prever():
    """Executa inferencia em uma nova amostra usando o ultimo modelo treinado."""
    modelo_obj = CACHE_MODELO.get("modelo_obj")
    if modelo_obj is None:
        return jsonify(
            {"ok": False, "erro": "Nenhum modelo treinado em memoria. Treine um modelo primeiro."}
        ), 400

    tipo = CACHE_MODELO["tipo"]
    modelo_nome = CACHE_MODELO["modelo"]
    n_features = len(CACHE_MODELO["feature_names"])
    class_names = CACHE_MODELO["class_names"]
    preview_img = None

    try:
        arquivo_img = request.files.get("imagem_file")
        if arquivo_img and arquivo_img.filename:
            if tipo != "imagem":
                raise ValueError("O modelo atual foi treinado em base tabular e nao aceita imagem.")
            altura = CACHE_MODELO["altura"]
            largura = CACHE_MODELO["largura"]
            tensor_img = processar_imagem_unica(arquivo_img.read(), altura, largura)
            preview_img = _preview_imagem_base64(tensor_img[0, 0])
            entrada = tensor_img if modelo_nome == "cnn" else tensor_img.reshape(1, -1)
        else:
            if request.is_json:
                payload = request.get_json(silent=True) or {}
                valores_raw = payload.get("valores")
                linha_csv = payload.get("linha_csv")
            else:
                valores_raw = None
                linha_csv = request.form.get("linha_csv")

            if valores_raw is not None:
                if len(valores_raw) != n_features:
                    raise ValueError(
                        f"Quantidade de atributos invalida: esperado {n_features}, recebido {len(valores_raw)}."
                    )
                valores = [_parse_float(v, f"Atributo {i + 1}") for i, v in enumerate(valores_raw)]
            elif linha_csv is not None:
                valores = _parse_linha_csv_valores(str(linha_csv), n_features)
            else:
                raise ValueError("Envie os atributos da amostra (ou uma imagem) para realizar a predicao.")

            arr = np.asarray(valores, dtype=float).reshape(1, -1)
            if tipo == "imagem":
                # Se usuario colou pixels em [0, 16] (como digits) ou [0, 255], normaliza de forma segura
                if arr.max() > 1.0:
                    escala = 16.0 if arr.max() <= 16.0 and CACHE_MODELO["altura"] == 8 else 255.0
                    arr = arr / escala
                arr = np.clip(arr, 0.0, 1.0)
                altura = CACHE_MODELO["altura"]
                largura = CACHE_MODELO["largura"]
                preview_img = _preview_imagem_base64(arr.reshape(altura, largura))
                entrada = arr.reshape(1, 1, altura, largura) if modelo_nome == "cnn" else arr
            else:
                media = CACHE_MODELO["media"]
                desvio = CACHE_MODELO["desvio"]
                entrada = (arr - media) / desvio

        classe_idx, probs = modelo_obj.prever_amostra(entrada)
        ranking = sorted(
            [{"classe": class_names[i], "prob": float(probs[i])} for i in range(len(class_names))],
            key=lambda item: item["prob"],
            reverse=True,
        )
        return jsonify(
            {
                "ok": True,
                "classe_prevista": class_names[classe_idx],
                "classe_idx": int(classe_idx),
                "probabilidades": ranking,
                "preview_img": preview_img,
            }
        )
    except ValueError as exc:
        return jsonify({"ok": False, "erro": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "erro": f"Erro ao realizar predicao: {exc}"}), 500


@app.route("/api/historico/limpar", methods=["POST"])
def api_historico_limpar():
    payload = request.get_json(silent=True) or {}
    modelo = payload.get("modelo")
    base_nome = payload.get("base_nome")

    if modelo and base_nome:
        HISTORICO_TREINOS[:] = [
            item
            for item in HISTORICO_TREINOS
            if not (item["modelo"] == modelo and item["base_nome"] == base_nome)
        ]
    else:
        HISTORICO_TREINOS.clear()

    return jsonify({"ok": True})


@app.route("/relatorio.pdf", methods=["GET"])
def baixar_relatorio_pdf():
    ultimo = CACHE_RESULTADO.get("ultimo")
    if not ultimo:
        return Response(
            "Treine um modelo antes de gerar o relatorio PDF.",
            status=400,
            mimetype="text/plain; charset=utf-8",
        )
    pdf_bytes = gerar_relatorio_pdf(ultimo)
    nome_modelo = ultimo["modelo"]
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="relatorio_{nome_modelo}.pdf"'
        },
    )


@app.route("/", methods=["GET", "POST"])
def index():
    form = _config_padrao()
    erro: str | None = None
    resultado: dict[str, Any] | None = None

    if request.method == "POST":
        for chave in form:
            if chave in request.form:
                form[chave] = request.form[chave]

        for chave_float in ("lr", "test_size"):
            form[chave_float] = str(form[chave_float]).strip().replace(",", ".")

        try:
            modelo = form["modelo"].strip().lower()
            base = form["base"].strip().lower()
            ativacao = form["ativacao"].strip().lower()

            lr = _parse_float(form["lr"], "Taxa de aprendizado", minimo=1e-6, maximo=10.0)
            max_ep = LIMITE_EPOCAS.get(modelo, 200)
            epocas = _parse_int(form["epocas"], "Epocas", minimo=1, maximo=max_ep)
            batch_size = _parse_int(form["batch_size"], "Tamanho do lote", minimo=1)
            test_size = _parse_float(form["test_size"], "Proporcao de teste", minimo=0.05, maximo=0.5)
            seed = _parse_int(form["seed"], "Semente aleatoria")

            # Processa CSV ou ZIP de imagens se enviado nesta requisicao
            arquivo_csv = request.files.get("csv_file")
            if arquivo_csv and arquivo_csv.filename:
                conteudo = arquivo_csv.read()
                info_csv = inspecionar_csv(conteudo, nome_arquivo=arquivo_csv.filename)
                CACHE_CSV["bytes"] = conteudo
                CACHE_CSV["nome"] = arquivo_csv.filename
                CACHE_CSV["feature_names"] = info_csv["feature_names"]
                CACHE_CSV["class_names"] = info_csv["class_names"]
                CACHE_CSV["n_amostras"] = info_csv["n_amostras"]

            arquivo_zip = request.files.get("zip_file")
            if arquivo_zip and arquivo_zip.filename:
                conteudo_zip = arquivo_zip.read()
                info_zip = inspecionar_zip_imagens(conteudo_zip, nome_arquivo=arquivo_zip.filename)
                CACHE_IMAGENS["bytes"] = conteudo_zip
                CACHE_IMAGENS["nome"] = arquivo_zip.filename
                CACHE_IMAGENS["feature_names"] = info_zip["feature_names"]
                CACHE_IMAGENS["class_names"] = info_zip["class_names"]
                CACHE_IMAGENS["n_amostras"] = info_zip["n_amostras"]
                CACHE_IMAGENS["altura"] = info_zip["altura"]
                CACHE_IMAGENS["largura"] = info_zip["largura"]

            dataset = carregar_base(
                nome_base=base,
                test_size=test_size,
                seed=seed,
                csv_bytes=CACHE_CSV["bytes"],
                csv_nome=CACHE_CSV["nome"],
                zip_bytes=CACHE_IMAGENS["bytes"],
                zip_nome=CACHE_IMAGENS["nome"],
            )

            if modelo == "perceptron":
                feat_x = _parse_int(form["feat_x"], "Atributo X", minimo=0, maximo=dataset["n_features"] - 1)
                feat_y = _parse_int(form["feat_y"], "Atributo Y", minimo=0, maximo=dataset["n_features"] - 1)
                if feat_x == feat_y:
                    raise ValueError("Escolha dois atributos diferentes (X e Y) para a fronteira de decisao do Perceptron.")
            else:
                feat_x = 0
                feat_y = min(1, dataset["n_features"] - 1)

            num_camadas_ocultas = (
                _parse_int(form["num_camadas_ocultas"], "Camadas ocultas", minimo=1, maximo=4)
                if modelo == "mlp"
                else 2
            )
            neuronios_ocultos = (
                _parse_int(form["neuronios_ocultos"], "Neuronios por camada", minimo=2, maximo=128)
                if modelo == "mlp"
                else 16
            )
            num_filtros = (
                _parse_int(form["num_filtros"], "Numero de filtros", minimo=2, maximo=16)
                if modelo == "cnn"
                else 6
            )
            kernel_size = (
                _parse_int(form["kernel_size"], "Tamanho do kernel", minimo=3, maximo=5)
                if modelo == "cnn"
                else 3
            )

            inicio_t = time.perf_counter()
            treino = treinar_modelo(
                modelo=modelo,
                ativacao=ativacao,
                dataset=dataset,
                lr=lr,
                epocas=epocas,
                batch_size=batch_size,
                seed=seed,
                num_camadas_ocultas=num_camadas_ocultas,
                neuronios_ocultos=neuronios_ocultos,
                num_filtros=num_filtros,
                kernel_size=kernel_size,
            )
            duracao_s = time.perf_counter() - inicio_t

            CACHE_MODELO["modelo"] = modelo
            CACHE_MODELO["modelo_obj"] = treino["modelo_obj"]
            CACHE_MODELO["tipo"] = dataset["tipo"]
            CACHE_MODELO["altura"] = dataset["altura"]
            CACHE_MODELO["largura"] = dataset["largura"]
            CACHE_MODELO["media"] = dataset["media"]
            CACHE_MODELO["desvio"] = dataset["desvio"]
            CACHE_MODELO["feature_names"] = dataset["feature_names"]
            CACHE_MODELO["class_names"] = dataset["class_names"]

            # Seleciona neuronio ou filtro para exibir historico detalhado
            if modelo == "cnn":
                idx_max = treino["n_neuronios_monitoraveis"] - 1
                alvo_idx = min(max(0, _parse_int(form["filtro_idx"], "Filtro", minimo=0)), idx_max)
                form["filtro_idx"] = str(alvo_idx)
            else:
                idx_max = treino["n_neuronios_monitoraveis"] - 1
                alvo_idx = min(max(0, _parse_int(form["neuronio_idx"], "Neuronio", minimo=0)), idx_max)
                form["neuronio_idx"] = str(alvo_idx)

            # Graficos comuns
            img_perda_acc = grafico_perda_acuracia(
                treino["perdas_treino"],
                treino["perdas_teste"],
                treino["acc_treino_hist"],
                treino["acc_teste_hist"],
            )
            img_matriz = grafico_matriz_confusao(
                dataset["y_test"],
                treino["y_pred_test"],
                dataset["class_names"],
            )
            img_normas = grafico_norma_variacao(treino["normas_por_camada"])

            # Historico do neuronio/filtro selecionado
            if modelo == "perceptron":
                W_arr = np.asarray([W[alvo_idx] for W in treino["historico_W"]], dtype=float)
                b_arr = np.asarray([b[alvo_idx] for b in treino["historico_b"]], dtype=float)
                nomes_pesos = dataset["feature_names"]
                rotulo_alvo = (
                    f"Neurônio {alvo_idx + 1} (saída — classe {dataset['class_names'][alvo_idx]})"
                    if dataset["n_classes"] > 2
                    else "Neurônio 1 (saída binária)"
                )
                titulo_evol = f"Ajuste dos parâmetros ao longo das épocas ({rotulo_alvo})"
            elif modelo == "mlp":
                W_arr = np.asarray([W[alvo_idx] for W in treino["historico_W_oculta1"]], dtype=float)
                b_arr = np.asarray([b[alvo_idx] for b in treino["historico_b_oculta1"]], dtype=float)
                nomes_pesos = dataset["feature_names"]
                rotulo_alvo = f"Neurônio {alvo_idx + 1} (1ª camada oculta)"
                titulo_evol = f"Ajuste dos parâmetros ao longo das épocas ({rotulo_alvo})"
            else:
                k = kernel_size
                W_arr = np.asarray(
                    [K[alvo_idx].reshape(-1) for K in treino["historico_kernels"]],
                    dtype=float,
                )
                b_arr = np.asarray([b[alvo_idx] for b in treino["historico_b_conv"]], dtype=float)
                nomes_pesos = [f"k[{r},{c}]" for r in range(k) for c in range(k)]
                rotulo_alvo = f"Filtro {alvo_idx + 1} (kernel {k}x{k})"
                titulo_evol = f"Ajuste dos pesos do kernel ao longo das épocas ({rotulo_alvo})"

            img_evolucao = grafico_evolucao_parametros(
                W_arr,
                b_arr,
                nomes_pesos=nomes_pesos,
                titulo=titulo_evol,
                max_pesos=9 if modelo == "cnn" else 8,
            )

            colunas_tabela, linhas_tabela, resumo_parametros, n_pesos_total = _montar_tabelas_parametros(
                W_arr,
                b_arr,
                nomes_pesos=nomes_pesos,
                epocas_totais=epocas,
                max_pesos_tabela=9 if modelo == "cnn" else 8,
            )

            img_fronteira = None
            auditoria_alvo = None
            if modelo == "perceptron":
                escala_rotulo = "escala [0, 1]" if dataset["tipo"] == "imagem" else "padronizado"
                img_fronteira = grafico_fronteira_decisao(
                    dataset["X_train"],
                    dataset["y_train"],
                    treino["historico_W"],
                    treino["historico_b"],
                    feat_x=feat_x,
                    feat_y=feat_y,
                    feature_names=dataset["feature_names"],
                    class_names=dataset["class_names"],
                    neuronio_idx=alvo_idx,
                    escala_rotulo=escala_rotulo,
                )
                pa = treino.get("primeira_atualizacao")
                if pa is not None:
                    auditoria_alvo = {
                        "neuronio_num": alvo_idx + 1,
                        "tamanho_lote": pa["tamanho_lote"],
                        "indice_amostra": pa["indice_amostra_lote"][0],
                        "x": pa["x_primeira"],
                        "t": float(pa["t_primeira"][alvo_idx]),
                        "z": float(pa["z_primeira"][alvo_idx]),
                        "y": float(pa["y_primeira"][alvo_idx]),
                        "erro": float(pa["erro_primeira"][alvo_idx]),
                        "deriv": float(pa["deriv_primeira"][alvo_idx]),
                        "w_antes": pa["W_antes_todos"][alvo_idx],
                        "b_antes": float(pa["b_antes_todos"][alvo_idx]),
                        "dw": pa["dW_todos"][alvo_idx],
                        "db": float(pa["db_todos"][alvo_idx]),
                        "w_depois": pa["W_depois_todos"][alvo_idx],
                        "b_depois": float(pa["b_depois_todos"][alvo_idx]),
                    }

            img_mapa_calor = None
            if modelo == "mlp":
                img_mapa_calor = grafico_mapa_calor_pesos(
                    treino["W_inicial_oculta1"],
                    treino["W_final_oculta1"],
                    titulo_camada="1a camada oculta",
                )

            img_filtros = None
            if modelo == "cnn":
                img_filtros = grafico_filtros_cnn(
                    treino["kernels_iniciais"],
                    treino["kernels_finais"],
                )

            HISTORICO_TREINOS.append(
                {
                    "modelo": modelo,
                    "base_nome": dataset["nome_exibicao"],
                    "ativacao_nome": ROTULOS_ATIVACAO.get(ativacao, ativacao),
                    "arquitetura": _resumo_arquitetura(
                        modelo,
                        num_camadas_ocultas,
                        neuronios_ocultos,
                        num_filtros,
                        kernel_size,
                    ),
                    "lr": lr,
                    "epocas": epocas,
                    "batch_size": batch_size,
                    "test_size": test_size,
                    "seed": seed,
                    "acc_treino_pct": treino["acc_treino"] * 100.0,
                    "acc_teste_pct": treino["acc_teste"] * 100.0,
                    "perda_final": float(treino["perda_final"]),
                    "perda_teste_final": float(treino["perdas_teste"][-1]),
                    "duracao_s": duracao_s,
                }
            )
            if len(HISTORICO_TREINOS) > LIMITE_HISTORICO:
                del HISTORICO_TREINOS[: len(HISTORICO_TREINOS) - LIMITE_HISTORICO]

            historico_modelo_base = [
                item
                for item in HISTORICO_TREINOS
                if item["modelo"] == modelo and item["base_nome"] == dataset["nome_exibicao"]
            ]

            resultado = {
                "modelo": modelo,
                "modelo_nome": {"perceptron": "Perceptron (NumPy)", "mlp": "MLP", "cnn": "CNN"}[modelo],
                "base_nome": dataset["nome_exibicao"],
                "ativacao_nome": ROTULOS_ATIVACAO.get(ativacao, ativacao),
                "lr": lr,
                "epocas": epocas,
                "batch_size": batch_size,
                "test_size": test_size,
                "seed": seed,
                "duracao_s": duracao_s,
                "n_treino": int(len(dataset["y_train"])),
                "n_teste": int(len(dataset["y_test"])),
                "n_features": dataset["n_features"],
                "n_classes": dataset["n_classes"],
                "acc_treino_pct": treino["acc_treino"] * 100.0,
                "acc_teste_pct": treino["acc_teste"] * 100.0,
                "perda_final": treino["perda_final"],
                "perda_teste_final": float(treino["perdas_teste"][-1]),
                "rotulo_alvo": rotulo_alvo,
                "n_neuronios_monitoraveis": treino["n_neuronios_monitoraveis"],
                "alvo_idx": alvo_idx,
                "colunas_tabela": colunas_tabela,
                "linhas_tabela": linhas_tabela,
                "resumo_parametros": resumo_parametros,
                "n_pesos_total": n_pesos_total,
                "img_perda_acc": img_perda_acc,
                "img_matriz": img_matriz,
                "img_evolucao": img_evolucao,
                "img_normas": img_normas,
                "img_fronteira": img_fronteira,
                "img_mapa_calor": img_mapa_calor,
                "img_filtros": img_filtros,
                "primeira_atualizacao": treino.get("primeira_atualizacao"),
                "auditoria_alvo": auditoria_alvo,
                "feature_names": dataset["feature_names"],
                "tipo_base": dataset["tipo"],
                "altura_img": dataset["altura"],
                "largura_img": dataset["largura"],
                "media_atributos": [float(v) for v in dataset["media"]],
                "historico_treinos": historico_modelo_base,
            }
            CACHE_RESULTADO["ultimo"] = resultado

        except (ValueError, NotImplementedError) as exc:
            erro = str(exc)
        except Exception as exc:
            erro = f"Erro inesperado ao processar o treinamento: {exc}"

    return render_template(
        "index.html",
        form=form,
        erro=erro,
        resultado=resultado,
        bases_meta=_metadados_bases_para_ui(),
        ativacoes_permitidas=ATIVACOES_PERMITIDAS,
        limites_epocas=LIMITE_EPOCAS,
        rotulos_ativacao=ROTULOS_ATIVACAO,
        csv_cache=CACHE_CSV,
        img_cache=CACHE_IMAGENS,
    )


if __name__ == "__main__":
    app.run(debug=True)
