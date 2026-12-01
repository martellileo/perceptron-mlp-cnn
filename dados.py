"""Carregamento e pre-processamento das bases de dados (embutidas e CSV)."""

from __future__ import annotations

import csv
import io
import posixpath
import zipfile
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.datasets import load_breast_cancer, load_digits, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def _nomes_atributos_digits() -> list[str]:
    return [f"pixel_{lin}_{col}" for lin in range(8) for col in range(8)]


def _nomes_atributos_imagem(altura: int, largura: int) -> list[str]:
    return [f"pixel_{lin}_{col}" for lin in range(altura) for col in range(largura)]


EXTENSOES_IMAGEM = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}
TAMANHO_IMAGEM_ZIP = 32
MAX_IMAGENS_ZIP = 2000


BASES_EMBUTIDAS: dict[str, dict[str, Any]] = {
    "iris": {
        "nome_exibicao": "Iris (3 classes)",
        "tipo": "tabular",
        "descricao": "Base tabular classica com 150 amostras, 4 atributos e 3 classes.",
        "feature_names": [
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ],
    },
    "breast_cancer": {
        "nome_exibicao": "Cancer de mama (2 classes)",
        "tipo": "tabular",
        "descricao": "Base tabular de classificacao binaria com 569 amostras e 30 atributos.",
        "feature_names": list(load_breast_cancer().feature_names),
    },
    "digits": {
        "nome_exibicao": "Digitos 8x8 (load_digits, 10 classes)",
        "tipo": "imagem",
        "descricao": "Imagens 8x8 em escala de cinza (1797 amostras, 10 classes). Compativel com CNN, MLP e Perceptron.",
        "feature_names": _nomes_atributos_digits(),
    },
}


def processar_imagem_unica(conteudo_bytes: bytes, altura: int, largura: int) -> np.ndarray:
    """Converte bytes de uma imagem (PNG/JPG/etc.) em tensor (1, 1, altura, largura) em [0, 1]."""
    try:
        with Image.open(io.BytesIO(conteudo_bytes)) as img:
            img_gray = img.convert("L").resize((largura, altura), Image.Resampling.LANCZOS)
            arr = np.asarray(img_gray, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Arquivo de imagem invalido ou corrompido: {exc}") from exc
    return np.clip(arr, 0.0, 1.0).reshape(1, 1, altura, largura)


def inspecionar_zip_imagens(
    conteudo_bytes: bytes,
    nome_arquivo: str = "imagens.zip",
    tamanho_img: int = TAMANHO_IMAGEM_ZIP,
) -> dict[str, Any]:
    """Le e valida um arquivo .zip com subpastas por classe contendo imagens."""
    if not conteudo_bytes:
        raise ValueError("O arquivo ZIP de imagens esta vazio.")

    try:
        zf = zipfile.ZipFile(io.BytesIO(conteudo_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Arquivo '{nome_arquivo}' nao e um ZIP valido.") from exc

    entradas: list[tuple[list[str], zipfile.ZipInfo]] = []
    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            caminho_norm = info.filename.replace("\\", "/").strip("/")
            partes = [p for p in caminho_norm.split("/") if p]
            if not partes:
                continue
            if any(p.startswith("__MACOSX") or p.startswith(".") for p in partes):
                continue
            _, ext = posixpath.splitext(partes[-1].lower())
            if ext not in EXTENSOES_IMAGEM:
                continue
            entradas.append((partes, info))

        if len(entradas) < 4:
            raise ValueError(
                f"O ZIP '{nome_arquivo}' precisa conter pelo menos 4 imagens validas "
                "organizadas em subpastas por classe (ex.: gatos/img1.png, cachorros/img2.png)."
            )

        # Remove prefixos comuns externos (ex.: minha_base/gatos/img1.png -> gatos/img1.png)
        while (
            all(len(partes) >= 3 for partes, _ in entradas)
            and len({partes[0] for partes, _ in entradas}) == 1
        ):
            entradas = [(partes[1:], info) for partes, info in entradas]

        if any(len(partes) < 2 for partes, _ in entradas):
            raise ValueError(
                "Organize as imagens em subpastas com o nome da classe "
                "(ex.: classe_a/foto1.png, classe_b/foto2.png)."
            )

        # Usa a pasta pai imediata da imagem como rotulo da classe
        entradas_por_classe: dict[str, list[zipfile.ZipInfo]] = {}
        for partes, info in entradas:
            classe = partes[-2].strip()
            entradas_por_classe.setdefault(classe, []).append(info)

        if len(entradas_por_classe) < 2:
            raise ValueError(
                f"O ZIP '{nome_arquivo}' precisa ter pelo menos 2 pastas de classes distintas."
            )

        # Se houver mais imagens que MAX_IMAGENS_ZIP, seleciona um subconjunto balanceado
        total_encontrado = sum(len(v) for v in entradas_por_classe.values())
        selecionadas: list[tuple[str, zipfile.ZipInfo]] = []
        if total_encontrado > MAX_IMAGENS_ZIP:
            por_classe = max(2, MAX_IMAGENS_ZIP // len(entradas_por_classe))
            for classe in sorted(entradas_por_classe):
                itens = entradas_por_classe[classe]
                if len(itens) > por_classe:
                    idxs = np.linspace(0, len(itens) - 1, por_classe, dtype=int)
                    itens = [itens[i] for i in idxs]
                for info in itens:
                    selecionadas.append((classe, info))
        else:
            for classe in sorted(entradas_por_classe):
                for info in entradas_por_classe[classe]:
                    selecionadas.append((classe, info))

        imagens: list[np.ndarray] = []
        rotulos_str: list[str] = []
        for classe, info in selecionadas:
            raw_img = zf.read(info)
            try:
                with Image.open(io.BytesIO(raw_img)) as img:
                    img_gray = img.convert("L").resize(
                        (tamanho_img, tamanho_img), Image.Resampling.LANCZOS
                    )
                    arr = np.asarray(img_gray, dtype=float) / 255.0
            except (UnidentifiedImageError, OSError) as exc:
                raise ValueError(
                    f"Nao foi possivel ler a imagem '{info.filename}' dentro do ZIP."
                ) from exc
            imagens.append(arr.reshape(-1))
            rotulos_str.append(classe)

    classes_unicas = sorted(set(rotulos_str))

    X = np.clip(np.vstack(imagens), 0.0, 1.0)
    return {
        "nome_arquivo": nome_arquivo,
        "feature_names": _nomes_atributos_imagem(tamanho_img, tamanho_img),
        "class_names": classes_unicas,
        "n_amostras": int(len(X)),
        "altura": int(tamanho_img),
        "largura": int(tamanho_img),
        "X": X,
        "rotulos_str": rotulos_str,
    }


def _decodificar_csv(conteudo_bytes: bytes) -> str:
    if not conteudo_bytes or not conteudo_bytes.strip():
        raise ValueError("O arquivo CSV esta vazio.")
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return conteudo_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Nao foi possivel decodificar o arquivo CSV (use UTF-8 ou Latin-1).")


def _detectar_separador(texto: str) -> str:
    amostra = "\n".join(texto.splitlines()[:10])
    try:
        dialeto = csv.Sniffer().sniff(amostra, delimiters=",;\t|")
        return dialeto.delimiter
    except csv.Error:
        primeira_linha = texto.splitlines()[0] if texto.splitlines() else ""
        if primeira_linha.count(";") >= primeira_linha.count(","):
            return ";" if ";" in primeira_linha else ","
        return ","


def inspecionar_csv(conteudo_bytes: bytes, nome_arquivo: str = "upload.csv") -> dict[str, Any]:
    """Le e valida um arquivo CSV (ultima coluna = classe, atributos numericos)."""
    texto = _decodificar_csv(conteudo_bytes)
    sep = _detectar_separador(texto)

    try:
        df = pd.read_csv(io.StringIO(texto), sep=sep)
    except Exception as exc:
        raise ValueError(
            f"CSV mal formatado ({nome_arquivo}): nao foi possivel ler a tabela ({exc})."
        ) from exc

    if df.empty or len(df) < 4:
        raise ValueError(
            f"O CSV '{nome_arquivo}' precisa ter pelo menos 4 amostras validas para treino e teste."
        )

    if df.shape[1] < 3:
        raise ValueError(
            f"O CSV '{nome_arquivo}' precisa ter pelo menos 2 colunas de atributos e 1 coluna de classe (ultima coluna)."
        )

    # Verifica colunas sem dados ou valores ausentes na classe
    col_classe = df.columns[-1]
    cols_atributos = list(df.columns[:-1])

    if df[col_classe].isna().any():
        raise ValueError(
            f"A coluna de classe '{col_classe}' contem valores vazios (NaN)."
        )

    # Garante que todos os atributos sao numericos e finitos
    X_df = df[cols_atributos].copy()
    for col in cols_atributos:
        if X_df[col].dtype == object:
            # Aceita eventualmente virgula decimal apenas se conversivel
            convertido = pd.to_numeric(
                X_df[col].astype(str).str.strip().str.replace(",", ".", regex=False),
                errors="coerce",
            )
        else:
            convertido = pd.to_numeric(X_df[col], errors="coerce")

        if convertido.isna().any():
            raise ValueError(
                f"O atributo '{col}' contem valores nao numericos ou ausentes. Todos os atributos devem ser numericos."
            )
        if not np.isfinite(convertido.to_numpy(dtype=float)).all():
            raise ValueError(f"O atributo '{col}' contem valores infinitos (Inf/-Inf).")
        X_df[col] = convertido.astype(float)

    df_limpo = X_df.copy()
    df_limpo[col_classe] = df[col_classe].astype(str).str.strip()

    classes_unicas = sorted(df_limpo[col_classe].unique().tolist())
    if len(classes_unicas) < 2:
        raise ValueError(
            f"A coluna de classe '{col_classe}' precisa ter pelo menos 2 classes distintas."
        )

    return {
        "nome_arquivo": nome_arquivo,
        "feature_names": [str(c) for c in cols_atributos],
        "target_name": str(col_classe),
        "class_names": classes_unicas,
        "n_amostras": int(len(df_limpo)),
        "df": df_limpo,
    }


def _padronizar_sem_vazamento(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Padroniza usando media e desvio calculados exclusivamente no conjunto de treino."""
    media = X_train.mean(axis=0)
    desvio = X_train.std(axis=0)
    desvio_seguro = np.where(desvio < 1e-12, 1.0, desvio)
    X_train_pad = (X_train - media) / desvio_seguro
    X_test_pad = (X_test - media) / desvio_seguro
    return X_train_pad, X_test_pad, media, desvio_seguro


def carregar_base(
    nome_base: str,
    test_size: float = 0.25,
    seed: int = 42,
    csv_bytes: bytes | None = None,
    csv_nome: str | None = None,
    zip_bytes: bytes | None = None,
    zip_nome: str | None = None,
) -> dict[str, Any]:
    """Carrega a base selecionada, divide treino/teste e aplica pre-processamento."""
    if not (0.05 <= float(test_size) <= 0.5):
        raise ValueError("A proporcao de teste deve estar entre 0.05 (5%) e 0.50 (50%).")

    seed = int(seed)
    test_size = float(test_size)
    altura, largura = 8, 8

    if nome_base == "iris":
        ds = load_iris()
        X = ds.data.astype(float)
        y = ds.target.astype(int)
        feature_names = list(ds.feature_names)
        class_names = [str(c) for c in ds.target_names]
        tipo = "tabular"
        nome_exibicao = BASES_EMBUTIDAS["iris"]["nome_exibicao"]

    elif nome_base == "breast_cancer":
        ds = load_breast_cancer()
        X = ds.data.astype(float)
        y = ds.target.astype(int)
        feature_names = list(ds.feature_names)
        class_names = [str(c) for c in ds.target_names]
        tipo = "tabular"
        nome_exibicao = BASES_EMBUTIDAS["breast_cancer"]["nome_exibicao"]

    elif nome_base == "digits":
        ds = load_digits()
        # Escala pixels para [0, 1] (load_digits vai de 0 a 16)
        X = ds.data.astype(float) / 16.0
        y = ds.target.astype(int)
        feature_names = _nomes_atributos_digits()
        class_names = [str(c) for c in ds.target_names]
        tipo = "imagem"
        nome_exibicao = BASES_EMBUTIDAS["digits"]["nome_exibicao"]

    elif nome_base == "csv":
        if not csv_bytes:
            raise ValueError(
                "Nenhum arquivo CSV foi enviado. Selecione a base CSV exclusiva antes de treinar."
            )
        info = inspecionar_csv(csv_bytes, nome_arquivo=csv_nome or "base_exclusiva.csv")
        df = info["df"]
        feature_names = info["feature_names"]
        X = df[feature_names].to_numpy(dtype=float)

        le = LabelEncoder()
        y = le.fit_transform(df[info["target_name"]].to_numpy())
        class_names = [str(c) for c in le.classes_]
        tipo = "tabular"
        nome_exibicao = f"CSV: {info['nome_arquivo']} ({len(class_names)} classes)"

    elif nome_base == "imagens_zip":
        if not zip_bytes:
            raise ValueError(
                "Nenhum arquivo ZIP de imagens foi enviado. Envie um .zip com subpastas por classe."
            )
        info = inspecionar_zip_imagens(zip_bytes, nome_arquivo=zip_nome or "imagens.zip")
        X = info["X"]
        le = LabelEncoder()
        y = le.fit_transform(np.asarray(info["rotulos_str"]))
        feature_names = info["feature_names"]
        class_names = [str(c) for c in le.classes_]
        tipo = "imagem"
        altura = info["altura"]
        largura = info["largura"]
        nome_exibicao = f"Imagens ({altura}x{largura}): {info['nome_arquivo']} ({len(class_names)} classes)"

    else:
        raise ValueError(f"Base de dados desconhecida: '{nome_base}'.")

    # Valida se e possivel fazer split estratificado mantendo ao menos 1 amostra por classe em treino e teste
    _, contagens = np.unique(y, return_counts=True)
    if np.any(contagens < 2):
        raise ValueError(
            "Cada classe precisa ter pelo menos 2 amostras para dividir em treino e teste."
        )

    n_amostras = len(y)
    n_classes = len(class_names)
    if int(round(n_amostras * test_size)) < n_classes or int(round(n_amostras * (1.0 - test_size))) < n_classes:
        stratify_opt = None
    else:
        stratify_opt = y

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify_opt
    )

    if tipo == "imagem":
        X_train = np.clip(X_train_raw, 0.0, 1.0)
        X_test = np.clip(X_test_raw, 0.0, 1.0)
        X_train_img = X_train.reshape(-1, 1, altura, largura)
        X_test_img = X_test.reshape(-1, 1, altura, largura)
        media = np.zeros(X_train.shape[1], dtype=float)
        desvio = np.ones(X_train.shape[1], dtype=float)
    else:
        X_train, X_test, media, desvio = _padronizar_sem_vazamento(X_train_raw, X_test_raw)
        X_train_img = None
        X_test_img = None

    return {
        "nome_base": nome_base,
        "nome_exibicao": nome_exibicao,
        "tipo": tipo,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_img": X_train_img,
        "X_test_img": X_test_img,
        "altura": altura if tipo == "imagem" else None,
        "largura": largura if tipo == "imagem" else None,
        "feature_names": feature_names,
        "class_names": class_names,
        "media": media,
        "desvio": desvio,
        "n_classes": n_classes,
        "n_features": len(feature_names),
    }
