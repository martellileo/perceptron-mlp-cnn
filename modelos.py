"""Modelos de redes neurais: Perceptron (NumPy), MLP e CNN com historico de parametros."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ATIVACOES_PERMITIDAS: dict[str, list[str]] = {
    "perceptron": ["degrau", "sigmoide", "tanh"],
    "mlp": ["sigmoide", "tanh", "relu", "leaky_relu"],
    "cnn": ["relu", "leaky_relu", "sigmoide", "tanh"],
}

LIMITE_EPOCAS: dict[str, int] = {
    "perceptron": 200,
    "mlp": 200,
    "cnn": 30,
}

ROTULOS_ATIVACAO: dict[str, str] = {
    "degrau": "Degrau",
    "sigmoide": "Sigmoide",
    "tanh": "Tanh",
    "relu": "ReLU",
    "leaky_relu": "Leaky ReLU",
}


def _degrau(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0, 0.0)


def _sigmoide(z: np.ndarray) -> np.ndarray:
    z_lim = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_lim))


def _tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def selecionar_epocas_tabela(total_epocas: int) -> list[int]:
    """Seleciona epocas representativas (incluindo 0 e a ultima) para a tabela."""
    candidatos = [0, 1, 2, 5, max(1, total_epocas // 2), total_epocas]
    epocas = sorted({e for e in candidatos if 0 <= e <= total_epocas})
    return epocas


def validar_parametros_treino(
    modelo: str,
    ativacao: str,
    lr: float,
    epocas: int,
    batch_size: int,
    dataset: dict[str, Any],
) -> None:
    """Valida combinacoes de modelo, base, ativacao e hiperparametros."""
    if modelo not in ATIVACOES_PERMITIDAS:
        raise ValueError(f"Modelo invalido: '{modelo}'. Escolha perceptron, mlp ou cnn.")

    permitidas = ATIVACOES_PERMITIDAS[modelo]
    if ativacao not in permitidas:
        nomes_permitidos = ", ".join(ROTULOS_ATIVACAO[a] for a in permitidas)
        if modelo == "mlp" and ativacao == "degrau":
            raise ValueError(
                "A funcao degrau nao e permitida no MLP porque sua derivada e nula "
                "e impede o aprendizado por gradiente (backpropagation). "
                f"Escolha entre: {nomes_permitidos}."
            )
        raise ValueError(
            f"Ativacao '{ROTULOS_ATIVACAO.get(ativacao, ativacao)}' nao e permitida para "
            f"{modelo.upper()}. Opcoes validas: {nomes_permitidos}."
        )

    if modelo == "cnn" and dataset["tipo"] != "imagem":
        raise ValueError(
            "A CNN requer uma base de imagens (como Digitos 8x8). "
            "A base selecionada e tabular; use Perceptron ou MLP para ela."
        )

    if not (0.0 < float(lr) <= 10.0):
        raise ValueError("A taxa de aprendizado deve ser maior que 0 e no maximo 10.")

    max_ep = LIMITE_EPOCAS[modelo]
    if not (1 <= int(epocas) <= max_ep):
        raise ValueError(
            f"O numero de epocas para {modelo.upper()} deve estar entre 1 e {max_ep}."
        )

    if int(batch_size) < 1:
        raise ValueError("O tamanho do lote (batch size) deve ser pelo menos 1.")


class PerceptronNumPy:
    """Perceptron implementado do zero com NumPy, com historico completo de pesos e bias."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        ativacao: str = "sigmoide",
        lr: float = 0.1,
        epocas: int = 50,
        batch_size: int = 16,
        seed: int = 42,
    ) -> None:
        if ativacao not in ATIVACOES_PERMITIDAS["perceptron"]:
            raise ValueError(f"Ativacao invalida para Perceptron: {ativacao}")

        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.n_out = 1 if self.n_classes == 2 else self.n_classes
        self.ativacao = ativacao
        self.lr = float(lr)
        self.epocas = int(epocas)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0.0, 0.3, size=(self.n_out, self.n_features)).astype(float)
        self.b = np.zeros(self.n_out, dtype=float)

        self.historico_W: list[np.ndarray] = [self.W.copy()]
        self.historico_b: list[np.ndarray] = [self.b.copy()]
        self.perdas_treino: list[float] = []
        self.perdas_teste: list[float] = []
        self.acc_treino: list[float] = []
        self.acc_teste: list[float] = []
        self.normas_variacao_W: list[float] = []
        self.normas_variacao_b: list[float] = []
        self.primeira_atualizacao: dict[str, Any] | None = None

    def _codificar_alvos(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=int)
        if self.n_out == 1:
            t = y.reshape(-1, 1).astype(float)
            if self.ativacao == "tanh":
                t = np.where(t == 1.0, 1.0, -1.0)
            return t

        if self.ativacao == "tanh":
            T = np.full((len(y), self.n_classes), -1.0, dtype=float)
            T[np.arange(len(y)), y] = 1.0
            return T

        T = np.zeros((len(y), self.n_classes), dtype=float)
        T[np.arange(len(y)), y] = 1.0
        return T

    def _forward(
        self, X: np.ndarray, W: np.ndarray | None = None, b: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        W_use = self.W if W is None else W
        b_use = self.b if b is None else b
        z = X @ W_use.T + b_use
        if self.ativacao == "degrau":
            y = _degrau(z)
        elif self.ativacao == "sigmoide":
            y = _sigmoide(z)
        else:
            y = _tanh(z)
        return z, y

    def prever_com_parametros(
        self, X: np.ndarray, W: np.ndarray | None = None, b: np.ndarray | None = None
    ) -> np.ndarray:
        z, y = self._forward(X, W=W, b=b)
        if self.n_out == 1:
            limiar = 0.0 if self.ativacao == "tanh" else 0.5
            return (y[:, 0] >= limiar).astype(int)
        if self.ativacao == "degrau":
            # Quando houver empate na saida binaria 0/1, usa z como desempate continuo
            return np.argmax(y + 1e-6 * _sigmoide(z), axis=1).astype(int)
        return np.argmax(y, axis=1).astype(int)

    def prever_amostra(self, X: np.ndarray) -> tuple[int, list[float]]:
        """Preve a classe e os escores normalizados para uma unica amostra."""
        X_arr = np.asarray(X, dtype=float).reshape(1, -1)
        z, y = self._forward(X_arr)
        classe = int(self.prever_com_parametros(X_arr)[0])
        if self.n_out == 1:
            if self.ativacao == "tanh":
                p1 = float(_sigmoide(z[0, 0]))
            elif self.ativacao == "degrau":
                p1 = float(_sigmoide(z[0, 0]))
            else:
                p1 = float(y[0, 0])
            return classe, [1.0 - p1, p1]
        z_row = z[0] - np.max(z[0])
        probs = np.exp(z_row) / np.sum(np.exp(z_row))
        return classe, [float(v) for v in probs]

    def _calcular_perda(self, X: np.ndarray, y_int: np.ndarray) -> float:
        T = self._codificar_alvos(y_int)
        _, y_pred = self._forward(X)
        return float(np.mean((T - y_pred) ** 2))

    def treinar(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + 1)
        T_train = self._codificar_alvos(y_train)
        n_amostras = len(X_train)
        bs = min(self.batch_size, n_amostras)

        # Registra metrica inicial (epoca 0) apenas para comparacao se necessario,
        # e historico por epoca de 1..epocas para os graficos
        for epoca in range(1, self.epocas + 1):
            perm = rng.permutation(n_amostras)
            W_antes_epoca = self.W.copy()
            b_antes_epoca = self.b.copy()

            for inicio in range(0, n_amostras, bs):
                idx = perm[inicio : inicio + bs]
                X_b = X_train[idx]
                T_b = T_train[idx]
                m = len(X_b)

                W_snapshot = self.W.copy()
                b_snapshot = self.b.copy()

                z, y_out = self._forward(X_b)
                erro = T_b - y_out

                if self.ativacao == "degrau":
                    deriv_lote = np.ones_like(y_out)
                    sinal = erro
                elif self.ativacao == "sigmoide":
                    deriv_lote = y_out * (1.0 - y_out)
                    sinal = erro * deriv_lote
                else:
                    deriv_lote = 1.0 - y_out**2
                    sinal = erro * deriv_lote

                dW = (self.lr / m) * (sinal.T @ X_b)
                db = (self.lr / m) * sinal.sum(axis=0)

                self.W += dW
                self.b += db

                if self.primeira_atualizacao is None:
                    self.primeira_atualizacao = {
                        "indice_amostra_lote": [int(i) for i in idx],
                        "tamanho_lote": int(m),
                        "x_primeira": X_b[0].tolist(),
                        "t_primeira": T_b[0].tolist(),
                        "z_primeira": z[0].tolist(),
                        "y_primeira": y_out[0].tolist(),
                        "erro_primeira": erro[0].tolist(),
                        "deriv_primeira": deriv_lote[0].tolist(),
                        "w_antes": W_snapshot[0].tolist(),
                        "b_antes": float(b_snapshot[0]),
                        "dw_aplicado": dW[0].tolist(),
                        "db_aplicado": float(db[0]),
                        "w_depois": self.W[0].tolist(),
                        "b_depois": float(self.b[0]),
                        "W_antes_todos": W_snapshot.tolist(),
                        "b_antes_todos": b_snapshot.tolist(),
                        "dW_todos": dW.tolist(),
                        "db_todos": db.tolist(),
                        "W_depois_todos": self.W.copy().tolist(),
                        "b_depois_todos": self.b.copy().tolist(),
                    }

            self.historico_W.append(self.W.copy())
            self.historico_b.append(self.b.copy())
            self.normas_variacao_W.append(
                float(np.linalg.norm(self.W - W_antes_epoca))
            )
            self.normas_variacao_b.append(
                float(np.linalg.norm(self.b - b_antes_epoca))
            )

            self.perdas_treino.append(self._calcular_perda(X_train, y_train))
            self.perdas_teste.append(self._calcular_perda(X_test, y_test))

            pred_tr = self.prever_com_parametros(X_train)
            pred_te = self.prever_com_parametros(X_test)
            self.acc_treino.append(float(np.mean(pred_tr == y_train)))
            self.acc_teste.append(float(np.mean(pred_te == y_test)))

        y_pred_train = self.prever_com_parametros(X_train)
        y_pred_test = self.prever_com_parametros(X_test)

        return {
            "modelo": "perceptron",
            "ativacao": self.ativacao,
            "acc_treino": float(np.mean(y_pred_train == y_train)),
            "acc_teste": float(np.mean(y_pred_test == y_test)),
            "perda_final": float(self.perdas_treino[-1]),
            "perdas_treino": self.perdas_treino,
            "perdas_teste": self.perdas_teste,
            "acc_treino_hist": self.acc_treino,
            "acc_teste_hist": self.acc_teste,
            "y_pred_test": y_pred_test,
            "historico_W": self.historico_W,
            "historico_b": self.historico_b,
            "normas_por_camada": {
                "Camada Unica (Saida)": self.normas_variacao_W,
            },
            "n_neuronios_monitoraveis": self.n_out,
            "primeira_atualizacao": self.primeira_atualizacao,
        }


def _criar_ativacao_torch(ativacao: str) -> nn.Module:
    if ativacao == "sigmoide":
        return nn.Sigmoid()
    if ativacao == "tanh":
        return nn.Tanh()
    if ativacao == "relu":
        return nn.ReLU()
    if ativacao == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError(f"Ativacao PyTorch desconhecida: '{ativacao}'.")


class MLPTorch:
    """MLP configuravel em PyTorch com snapshot de pesos e bias a cada epoca."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        num_camadas_ocultas: int = 2,
        neuronios_ocultos: int = 16,
        ativacao: str = "relu",
        lr: float = 0.1,
        epocas: int = 50,
        batch_size: int = 16,
        seed: int = 42,
    ) -> None:
        if ativacao not in ATIVACOES_PERMITIDAS["mlp"]:
            raise ValueError(f"Ativacao invalida para MLP: {ativacao}")
        if not (1 <= int(num_camadas_ocultas) <= 4):
            raise ValueError("O MLP deve ter entre 1 e 4 camadas ocultas.")
        if not (2 <= int(neuronios_ocultos) <= 128):
            raise ValueError("Cada camada oculta do MLP deve ter entre 2 e 128 neuronios.")

        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.num_camadas_ocultas = int(num_camadas_ocultas)
        self.neuronios_ocultos = int(neuronios_ocultos)
        self.ativacao = ativacao
        self.lr = float(lr)
        self.epocas = int(epocas)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        camadas: list[nn.Module] = []
        self.camadas_lineares: list[nn.Linear] = []
        self.nomes_camadas: list[str] = []

        dim_in = self.n_features
        for i in range(self.num_camadas_ocultas):
            lin = nn.Linear(dim_in, self.neuronios_ocultos)
            camadas.append(lin)
            camadas.append(_criar_ativacao_torch(self.ativacao))
            self.camadas_lineares.append(lin)
            self.nomes_camadas.append(f"Camada Oculta {i + 1}")
            dim_in = self.neuronios_ocultos

        lin_saida = nn.Linear(dim_in, self.n_classes)
        camadas.append(lin_saida)
        self.camadas_lineares.append(lin_saida)
        self.nomes_camadas.append("Camada Saida")

        self.net = nn.Sequential(*camadas)

    def _snapshot_pesos(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [
            (
                lin.weight.detach().cpu().numpy().copy(),
                lin.bias.detach().cpu().numpy().copy(),
            )
            for lin in self.camadas_lineares
        ]

    def treinar(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, Any]:
        torch.manual_seed(self.seed)
        X_tr_t = torch.tensor(X_train, dtype=torch.float32)
        y_tr_t = torch.tensor(y_train, dtype=torch.long)
        X_te_t = torch.tensor(X_test, dtype=torch.float32)
        y_te_t = torch.tensor(y_test, dtype=torch.long)

        gerador = torch.Generator().manual_seed(self.seed + 1)
        loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t),
            batch_size=min(self.batch_size, len(X_train)),
            shuffle=True,
            generator=gerador,
        )

        criterio = nn.CrossEntropyLoss()
        otimizador = torch.optim.SGD(self.net.parameters(), lr=self.lr)

        snapshots = [self._snapshot_pesos()]  # epoca 0
        normas_por_camada: dict[str, list[float]] = {n: [] for n in self.nomes_camadas}
        perdas_treino: list[float] = []
        perdas_teste: list[float] = []
        acc_treino_hist: list[float] = []
        acc_teste_hist: list[float] = []

        for _ in range(1, self.epocas + 1):
            snap_antes = snapshots[-1]
            self.net.train()
            for xb, yb in loader:
                otimizador.zero_grad()
                logits = self.net(xb)
                perda = criterio(logits, yb)
                perda.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                otimizador.step()

            snap_depois = self._snapshot_pesos()
            snapshots.append(snap_depois)

            for idx_c, nome_c in enumerate(self.nomes_camadas):
                w_antes, _ = snap_antes[idx_c]
                w_depois, _ = snap_depois[idx_c]
                normas_por_camada[nome_c].append(float(np.linalg.norm(w_depois - w_antes)))

            self.net.eval()
            with torch.no_grad():
                logits_tr = self.net(X_tr_t)
                logits_te = self.net(X_te_t)
                perdas_treino.append(float(criterio(logits_tr, y_tr_t).item()))
                perdas_teste.append(float(criterio(logits_te, y_te_t).item()))
                pred_tr = logits_tr.argmax(dim=1).cpu().numpy()
                pred_te = logits_te.argmax(dim=1).cpu().numpy()
                acc_treino_hist.append(float(np.mean(pred_tr == y_train)))
                acc_teste_hist.append(float(np.mean(pred_te == y_test)))

        historico_W_oculta1 = [snap[0][0] for snap in snapshots]
        historico_b_oculta1 = [snap[0][1] for snap in snapshots]

        return {
            "modelo": "mlp",
            "modelo_obj": self,
            "ativacao": self.ativacao,
            "acc_treino": acc_treino_hist[-1],
            "acc_teste": acc_teste_hist[-1],
            "perda_final": perdas_treino[-1],
            "perdas_treino": perdas_treino,
            "perdas_teste": perdas_teste,
            "acc_treino_hist": acc_treino_hist,
            "acc_teste_hist": acc_teste_hist,
            "y_pred_test": pred_te,
            "historico_W_oculta1": historico_W_oculta1,
            "historico_b_oculta1": historico_b_oculta1,
            "W_inicial_oculta1": historico_W_oculta1[0],
            "W_final_oculta1": historico_W_oculta1[-1],
            "normas_por_camada": normas_por_camada,
            "n_neuronios_monitoraveis": self.neuronios_ocultos,
        }

    def prever_amostra(self, X: np.ndarray) -> tuple[int, list[float]]:
        """Preve a classe e probabilidades Softmax para uma unica amostra."""
        self.net.eval()
        with torch.no_grad():
            t_in = torch.tensor(np.asarray(X, dtype=np.float32).reshape(1, -1))
            logits = self.net(t_in)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            return int(np.argmax(probs)), [float(v) for v in probs]


class CNNTorch:
    """CNN simples em PyTorch (Conv -> Ativacao -> MaxPool -> Densa) com historico de filtros."""

    def __init__(
        self,
        altura: int,
        largura: int,
        n_classes: int,
        num_filtros: int = 6,
        kernel_size: int = 3,
        ativacao: str = "relu",
        lr: float = 0.05,
        epocas: int = 15,
        batch_size: int = 32,
        seed: int = 42,
    ) -> None:
        if ativacao not in ATIVACOES_PERMITIDAS["cnn"]:
            raise ValueError(f"Ativacao invalida para CNN: {ativacao}")
        if not (2 <= int(num_filtros) <= 16):
            raise ValueError("O numero de filtros da CNN deve estar entre 2 e 16.")
        if int(kernel_size) not in (3, 5):
            raise ValueError("O tamanho do kernel da CNN deve ser 3 (3x3) ou 5 (5x5).")

        self.altura = int(altura)
        self.largura = int(largura)
        self.n_classes = int(n_classes)
        self.num_filtros = int(num_filtros)
        self.kernel_size = int(kernel_size)
        self.ativacao = ativacao
        self.lr = float(lr)
        self.epocas = int(epocas)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        pool_k = 2
        pad1 = self.kernel_size // 2
        self.conv = nn.Conv2d(1, self.num_filtros, kernel_size=self.kernel_size, padding=pad1)
        act1 = _criar_ativacao_torch(self.ativacao)
        pool1 = nn.MaxPool2d(kernel_size=pool_k, stride=pool_k)

        camadas: list[nn.Module] = [
            self.conv,
            nn.BatchNorm2d(self.num_filtros),
            act1,
            pool1,
        ]
        canais_atuais = self.num_filtros
        h_atual = self.altura // pool_k
        w_atual = self.largura // pool_k

        # Blocos convolucionais adicionais para imagens maiores (ex.: 32x32 do upload .zip)
        if min(self.altura, self.largura) >= 16:
            filt2 = min(64, max(16, self.num_filtros * 2))
            camadas.extend(
                [
                    nn.Conv2d(canais_atuais, filt2, kernel_size=3, padding=1),
                    nn.BatchNorm2d(filt2),
                    _criar_ativacao_torch(self.ativacao),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ]
            )
            canais_atuais = filt2
            h_atual //= 2
            w_atual //= 2

        if min(self.altura, self.largura) >= 32:
            filt3 = min(128, canais_atuais * 2)
            camadas.extend(
                [
                    nn.Conv2d(canais_atuais, filt3, kernel_size=3, padding=1),
                    nn.BatchNorm2d(filt3),
                    _criar_ativacao_torch(self.ativacao),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ]
            )
            canais_atuais = filt3
            h_atual //= 2
            w_atual //= 2

        if h_atual < 1 or w_atual < 1:
            raise ValueError(
                f"Kernel {self.kernel_size}x{self.kernel_size} e grande demais para imagens {self.altura}x{self.largura}."
            )

        hidden_fc = 64 if min(self.altura, self.largura) >= 16 else 32
        self.fc = nn.Linear(hidden_fc, self.n_classes)
        camadas.extend(
            [
                nn.Flatten(),
                nn.Dropout(p=0.25),
                nn.Linear(canais_atuais * h_atual * w_atual, hidden_fc),
                _criar_ativacao_torch(self.ativacao),
                nn.Dropout(p=0.2),
                self.fc,
            ]
        )
        self.net = nn.Sequential(*camadas)

    def _snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kernels = self.conv.weight.detach().cpu().numpy()[:, 0, :, :].copy()
        bias_conv = self.conv.bias.detach().cpu().numpy().copy()
        w_fc = self.fc.weight.detach().cpu().numpy().copy()
        return kernels, bias_conv, w_fc

    def treinar(
        self,
        X_train_img: np.ndarray,
        y_train: np.ndarray,
        X_test_img: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, Any]:
        torch.manual_seed(self.seed)
        X_tr_t = torch.tensor(X_train_img, dtype=torch.float32)
        y_tr_t = torch.tensor(y_train, dtype=torch.long)
        X_te_t = torch.tensor(X_test_img, dtype=torch.float32)
        y_te_t = torch.tensor(y_test, dtype=torch.long)

        gerador = torch.Generator().manual_seed(self.seed + 1)
        loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t),
            batch_size=min(self.batch_size, len(X_train_img)),
            shuffle=True,
            generator=gerador,
        )

        criterio = nn.CrossEntropyLoss()
        lr_adam = min(self.lr, 0.01)
        otimizador = torch.optim.Adam(self.net.parameters(), lr=lr_adam, weight_decay=1e-4)
        usar_flip = min(self.altura, self.largura) >= 16

        k0, b0, fc0 = self._snapshot()
        historico_kernels = [k0]
        historico_b_conv = [b0]
        fc_anterior = fc0

        normas_conv: list[float] = []
        normas_fc: list[float] = []
        perdas_treino: list[float] = []
        perdas_teste: list[float] = []
        acc_treino_hist: list[float] = []
        acc_teste_hist: list[float] = []

        for _ in range(1, self.epocas + 1):
            k_antes = historico_kernels[-1]
            self.net.train()
            for xb, yb in loader:
                if usar_flip:
                    mask_flip = torch.rand(xb.size(0), generator=gerador) < 0.5
                    if mask_flip.any():
                        xb = xb.clone()
                        xb[mask_flip] = torch.flip(xb[mask_flip], dims=[3])
                otimizador.zero_grad()
                logits = self.net(xb)
                perda = criterio(logits, yb)
                perda.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                otimizador.step()

            k_depois, b_depois, fc_depois = self._snapshot()
            historico_kernels.append(k_depois)
            historico_b_conv.append(b_depois)
            normas_conv.append(float(np.linalg.norm(k_depois - k_antes)))
            normas_fc.append(float(np.linalg.norm(fc_depois - fc_anterior)))
            fc_anterior = fc_depois

            self.net.eval()
            with torch.no_grad():
                logits_tr = self.net(X_tr_t)
                logits_te = self.net(X_te_t)
                perdas_treino.append(float(criterio(logits_tr, y_tr_t).item()))
                perdas_teste.append(float(criterio(logits_te, y_te_t).item()))
                pred_tr = logits_tr.argmax(dim=1).cpu().numpy()
                pred_te = logits_te.argmax(dim=1).cpu().numpy()
                acc_treino_hist.append(float(np.mean(pred_tr == y_train)))
                acc_teste_hist.append(float(np.mean(pred_te == y_test)))

        return {
            "modelo": "cnn",
            "modelo_obj": self,
            "ativacao": self.ativacao,
            "acc_treino": acc_treino_hist[-1],
            "acc_teste": acc_teste_hist[-1],
            "perda_final": perdas_treino[-1],
            "perdas_treino": perdas_treino,
            "perdas_teste": perdas_teste,
            "acc_treino_hist": acc_treino_hist,
            "acc_teste_hist": acc_teste_hist,
            "y_pred_test": pred_te,
            "historico_kernels": historico_kernels,
            "historico_b_conv": historico_b_conv,
            "kernels_iniciais": historico_kernels[0],
            "kernels_finais": historico_kernels[-1],
            "normas_por_camada": {
                "Camada Convolucional": normas_conv,
                "Camada Densa (Saida)": normas_fc,
            },
            "n_neuronios_monitoraveis": self.num_filtros,
        }

    def prever_amostra(self, X_img: np.ndarray) -> tuple[int, list[float]]:
        """Preve a classe e probabilidades Softmax para uma unica imagem (1, 1, H, W)."""
        self.net.eval()
        with torch.no_grad():
            t_in = torch.tensor(
                np.asarray(X_img, dtype=np.float32).reshape(1, 1, self.altura, self.largura)
            )
            logits = self.net(t_in)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            return int(np.argmax(probs)), [float(v) for v in probs]


def treinar_modelo(
    modelo: str,
    ativacao: str,
    dataset: dict[str, Any],
    lr: float = 0.1,
    epocas: int = 50,
    batch_size: int = 16,
    seed: int = 42,
    num_camadas_ocultas: int = 1,
    neuronios_ocultos: int = 16,
    num_filtros: int = 6,
    kernel_size: int = 3,
) -> dict[str, Any]:
    """Valida e executa o treinamento do modelo selecionado."""
    validar_parametros_treino(modelo, ativacao, lr, epocas, batch_size, dataset)

    if modelo == "perceptron":
        rede = PerceptronNumPy(
            n_features=dataset["n_features"],
            n_classes=dataset["n_classes"],
            ativacao=ativacao,
            lr=lr,
            epocas=epocas,
            batch_size=batch_size,
            seed=seed,
        )
        res = rede.treinar(
            dataset["X_train"],
            dataset["y_train"],
            dataset["X_test"],
            dataset["y_test"],
        )
        res["modelo_obj"] = rede
        return res

    if modelo == "mlp":
        rede_mlp = MLPTorch(
            n_features=dataset["n_features"],
            n_classes=dataset["n_classes"],
            num_camadas_ocultas=num_camadas_ocultas,
            neuronios_ocultos=neuronios_ocultos,
            ativacao=ativacao,
            lr=lr,
            epocas=epocas,
            batch_size=batch_size,
            seed=seed,
        )
        return rede_mlp.treinar(
            dataset["X_train"],
            dataset["y_train"],
            dataset["X_test"],
            dataset["y_test"],
        )

    if modelo == "cnn":
        X_tr_img = dataset["X_train_img"]
        X_te_img = dataset["X_test_img"]
        if X_tr_img is None or X_te_img is None:
            raise ValueError("A base selecionada nao contem imagens validas para a CNN.")
        rede_cnn = CNNTorch(
            altura=X_tr_img.shape[2],
            largura=X_tr_img.shape[3],
            n_classes=dataset["n_classes"],
            num_filtros=num_filtros,
            kernel_size=kernel_size,
            ativacao=ativacao,
            lr=lr,
            epocas=epocas,
            batch_size=batch_size,
            seed=seed,
        )
        return rede_cnn.treinar(
            X_tr_img,
            dataset["y_train"],
            X_te_img,
            dataset["y_test"],
        )

    raise ValueError(f"Modelo desconhecido: '{modelo}'.")
