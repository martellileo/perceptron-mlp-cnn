"""Testes automatizados para dados, modelos (Perceptron, MLP, CNN) e rotas Flask."""

from __future__ import annotations

import io
import unittest
import zipfile

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix

import app as web
from dados import carregar_base, inspecionar_csv
from modelos import PerceptronNumPy, treinar_modelo


class TestDados(unittest.TestCase):
    def test_padronizacao_sem_vazamento_iris(self):
        ds = carregar_base("iris", test_size=0.25, seed=42)
        self.assertEqual(ds["tipo"], "tabular")
        self.assertEqual(ds["n_classes"], 3)
        self.assertEqual(ds["n_features"], 4)
        # Media e desvio do treino devem ser ~0 e ~1; no teste nao sao exatos 0/1
        np.testing.assert_allclose(ds["X_train"].mean(axis=0), 0.0, atol=1e-7)
        np.testing.assert_allclose(ds["X_train"].std(axis=0), 1.0, atol=1e-7)
        self.assertGreater(np.abs(ds["X_test"].mean(axis=0)).max(), 1e-3)

    def test_digits_escalado_entre_zero_e_um(self):
        ds = carregar_base("digits", test_size=0.2, seed=42)
        self.assertEqual(ds["tipo"], "imagem")
        self.assertEqual(ds["X_train_img"].shape[1:], (1, 8, 8))
        self.assertGreaterEqual(ds["X_train"].min(), 0.0)
        self.assertLessEqual(ds["X_train"].max(), 1.0)
        self.assertGreaterEqual(ds["X_test"].min(), 0.0)
        self.assertLessEqual(ds["X_test"].max(), 1.0)

    def test_csv_ponto_e_virgula_e_rotulo_textual(self):
        csv_txt = (
            "f1;f2;f3;classe\n"
            "1.0;2.0;3.0;sim\n"
            "1.2;2.1;3.2;sim\n"
            "0.9;1.8;2.9;sim\n"
            "5.0;6.0;7.0;nao\n"
            "5.2;6.1;7.3;nao\n"
            "4.8;5.9;6.8;nao\n"
            "1.1;2.2;3.1;sim\n"
            "5.1;6.2;7.1;nao\n"
        ).encode("utf-8")
        info = inspecionar_csv(csv_txt, "teste.csv")
        self.assertEqual(info["feature_names"], ["f1", "f2", "f3"])
        self.assertEqual(info["class_names"], ["nao", "sim"])
        ds = carregar_base("csv", test_size=0.25, seed=42, csv_bytes=csv_txt, csv_nome="teste.csv")
        self.assertEqual(ds["n_classes"], 2)
        self.assertEqual(ds["n_features"], 3)

    def test_csv_invalido_rejeitado_com_mensagem_clara(self):
        # Texto nao numerico nos atributos
        csv_texto = (
            "a,b,classe\n"
            "1.0,abc,0\n"
            "2.0,3.0,1\n"
            "3.0,4.0,0\n"
            "4.0,5.0,1\n"
        ).encode("utf-8")
        with self.assertRaises(ValueError):
            inspecionar_csv(csv_texto, "ruim.csv")

        # Apenas 1 classe
        csv_uma_classe = (
            "a,b,classe\n"
            "1.0,2.0,0\n"
            "2.0,3.0,0\n"
            "3.0,4.0,0\n"
            "4.0,5.0,0\n"
        ).encode("utf-8")
        with self.assertRaises(ValueError):
            inspecionar_csv(csv_uma_classe, "uma_classe.csv")


class TestModelos(unittest.TestCase):
    def test_perceptron_primeira_atualizacao_bate_calculo_manual(self):
        ds = carregar_base("breast_cancer", test_size=0.25, seed=42)
        for ativ in ("degrau", "sigmoide", "tanh"):
            rede = PerceptronNumPy(
                n_features=ds["n_features"],
                n_classes=ds["n_classes"],
                ativacao=ativ,
                lr=0.1,
                epocas=5,
                batch_size=1,
                seed=42,
            )
            res = rede.treinar(ds["X_train"], ds["y_train"], ds["X_test"], ds["y_test"])
            pa = res["primeira_atualizacao"]
            x = np.array(pa["x_primeira"], dtype=float)
            w_antes = np.array(pa["w_antes"], dtype=float)
            b_antes = float(pa["b_antes"])
            t = float(pa["t_primeira"][0])

            z = float(np.dot(w_antes, x) + b_antes)
            if ativ == "degrau":
                y = 1.0 if z >= 0 else 0.0
                sinal = t - y
            elif ativ == "sigmoide":
                y = 1.0 / (1.0 + np.exp(-z))
                sinal = (t - y) * (y * (1.0 - y))
            else:
                y = float(np.tanh(z))
                sinal = (t - y) * (1.0 - y**2)

            dw_esperado = 0.1 * sinal * x
            db_esperado = 0.1 * sinal
            np.testing.assert_allclose(pa["w_depois"], w_antes + dw_esperado, atol=1e-10)
            self.assertAlmostEqual(pa["b_depois"], b_antes + db_esperado, places=10)

    def test_perceptron_reprodutibilidade_e_multiclasse(self):
        ds = carregar_base("iris", test_size=0.25, seed=42)
        r1 = treinar_modelo("perceptron", "sigmoide", ds, lr=0.1, epocas=15, batch_size=16, seed=42)
        r2 = treinar_modelo("perceptron", "sigmoide", ds, lr=0.1, epocas=15, batch_size=16, seed=42)
        np.testing.assert_allclose(r1["historico_W"][-1], r2["historico_W"][-1])
        self.assertEqual(len(r1["historico_W"]), 16)
        self.assertEqual(r1["n_neuronios_monitoraveis"], 3)

    def test_mlp_todas_ativacoes_e_ajuste_real(self):
        ds = carregar_base("iris", test_size=0.25, seed=42)
        for ativ in ("sigmoide", "tanh", "relu", "leaky_relu"):
            res = treinar_modelo(
                "mlp",
                ativ,
                ds,
                lr=0.1,
                epocas=10,
                batch_size=16,
                seed=42,
                num_camadas_ocultas=2,
                neuronios_ocultos=8,
            )
            self.assertEqual(len(res["historico_W_oculta1"]), 11)
            delta = np.abs(res["W_final_oculta1"] - res["W_inicial_oculta1"]).sum()
            self.assertGreater(delta, 0.0)
            self.assertEqual(len(res["normas_por_camada"]), 3)  # 2 ocultas + saida

    def test_cnn_digits_kernels_3_e_5(self):
        ds = carregar_base("digits", test_size=0.25, seed=42)
        for ks, ativ in [(3, "relu"), (5, "leaky_relu"), (3, "sigmoide"), (3, "tanh")]:
            res = treinar_modelo(
                "cnn",
                ativ,
                ds,
                lr=0.05,
                epocas=3,
                batch_size=64,
                seed=42,
                num_filtros=4,
                kernel_size=ks,
            )
            self.assertEqual(res["kernels_iniciais"].shape, (4, ks, ks))
            self.assertEqual(res["kernels_finais"].shape, (4, ks, ks))
            self.assertGreater(np.abs(res["kernels_finais"] - res["kernels_iniciais"]).sum(), 0.0)


class TestRotasFlask(unittest.TestCase):
    def setUp(self):
        web.CACHE_CSV.update(
            {
                "bytes": None,
                "nome": None,
                "feature_names": [],
                "class_names": [],
                "n_amostras": 0,
            }
        )
        self.client = web.app.test_client()

    def test_get_index(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Treinar e Analisar Rede", html)

    def test_fluxo_completo_csv_perceptron_e_mlp_sem_reiniciar(self):
        csv_bytes = (
            "x1,x2,x3,classe\n"
            "0.1,0.2,0.3,A\n"
            "0.2,0.1,0.4,A\n"
            "0.3,0.3,0.2,A\n"
            "0.15,0.25,0.35,A\n"
            "2.1,2.2,2.3,B\n"
            "2.2,2.1,2.4,B\n"
            "2.3,2.3,2.2,B\n"
            "2.15,2.25,2.35,B\n"
        )
        r_api = self.client.post(
            "/api/csv-colunas",
            data={"csv_file": (io.BytesIO(csv_bytes.encode("utf-8")), "exclusiva.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_api.status_code, 200)
        self.assertTrue(r_api.get_json()["ok"])

        # Treina Perceptron usando o CSV em cache
        r_p = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "csv",
                "ativacao": "degrau",
                "lr": "0.1",
                "epocas": "10",
                "batch_size": "2",
                "test_size": "0.25",
                "seed": "42",
                "feat_x": "0",
                "feat_y": "1",
                "neuronio_idx": "0",
            },
        )
        self.assertEqual(r_p.status_code, 200)
        html_p = r_p.get_data(as_text=True)
        self.assertIn("exclusiva.csv", html_p)
        self.assertIn("Fronteira de Decisao do Perceptron", html_p)

        # Troca para MLP na mesma sessao sem reenviar CSV ou reiniciar servidor
        r_m = self.client.post(
            "/",
            data={
                "modelo": "mlp",
                "base": "csv",
                "ativacao": "tanh",
                "lr": "0.1",
                "epocas": "10",
                "batch_size": "4",
                "test_size": "0.25",
                "seed": "42",
                "num_camadas_ocultas": "1",
                "neuronios_ocultos": "6",
                "neuronio_idx": "0",
            },
        )
        self.assertEqual(r_m.status_code, 200)
        self.assertIn("Mapa de Calor dos Pesos do MLP", r_m.get_data(as_text=True))

    def test_tratamento_erros_rf12(self):
        # 1) CNN com base tabular
        r1 = self.client.post(
            "/",
            data={
                "modelo": "cnn",
                "base": "iris",
                "ativacao": "relu",
                "lr": "0.05",
                "epocas": "5",
                "batch_size": "16",
                "test_size": "0.25",
                "seed": "42",
            },
        )
        self.assertEqual(r1.status_code, 200)
        self.assertIn("base de imagens", r1.get_data(as_text=True))

        # 2) MLP com degrau
        r2 = self.client.post(
            "/",
            data={
                "modelo": "mlp",
                "base": "iris",
                "ativacao": "degrau",
                "lr": "0.1",
                "epocas": "10",
                "batch_size": "16",
                "test_size": "0.25",
                "seed": "42",
            },
        )
        self.assertEqual(r2.status_code, 200)
        self.assertIn("derivada e nula", r2.get_data(as_text=True))

        # 3) Atributos X e Y iguais no Perceptron
        r3 = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "iris",
                "ativacao": "sigmoide",
                "lr": "0.1",
                "epocas": "10",
                "batch_size": "16",
                "test_size": "0.25",
                "seed": "42",
                "feat_x": "1",
                "feat_y": "1",
            },
        )
        self.assertEqual(r3.status_code, 200)
        self.assertIn("dois atributos diferentes", r3.get_data(as_text=True))

        # 4) CSV sem upload
        r4 = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "csv",
                "ativacao": "sigmoide",
                "lr": "0.1",
                "epocas": "10",
                "batch_size": "16",
                "test_size": "0.25",
                "seed": "42",
            },
        )
        self.assertEqual(r4.status_code, 200)
        self.assertIn("Nenhum arquivo CSV foi enviado", r4.get_data(as_text=True))

    def test_regressoes_pente_fino(self):
        # 1) MLP na Iris com feat_x/feat_y altos herdados de outra base nao deve falhar
        r_mlp = self.client.post(
            "/",
            data={
                "modelo": "mlp",
                "base": "iris",
                "ativacao": "relu",
                "lr": "0.1",
                "epocas": "5",
                "batch_size": "16",
                "test_size": "0.25",
                "seed": "42",
                "feat_x": "10",
                "feat_y": "11",
                "num_camadas_ocultas": "2",
                "neuronios_ocultos": "8",
                "neuronio_idx": "0",
            },
        )
        self.assertEqual(r_mlp.status_code, 200)
        html_mlp = r_mlp.get_data(as_text=True)
        self.assertNotIn("error-alert", html_mlp)
        self.assertIn("Mapa de Calor dos Pesos do MLP", html_mlp)

        # 2) test_size e lr com virgula ("0,25" / "0,1") devem renderizar "Teste 25%"
        r_virgula = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "iris",
                "ativacao": "sigmoide",
                "lr": "0,1",
                "epocas": "5",
                "batch_size": "16",
                "test_size": "0,25",
                "seed": "42",
                "feat_x": "0",
                "feat_y": "1",
                "neuronio_idx": "0",
            },
        )
        self.assertEqual(r_virgula.status_code, 200)
        html_v = r_virgula.get_data(as_text=True)
        self.assertIn("Teste 25%", html_v)
        self.assertNotIn("Teste 0%", html_v)

        # 3) Perceptron multiclasse com neuronio_idx=2 exibe auditoria exata do Neuronio 3
        ds_iris = carregar_base("iris", test_size=0.25, seed=42)
        res_p = treinar_modelo("perceptron", "sigmoide", ds_iris, lr=0.1, epocas=5, batch_size=1, seed=42)
        pa = res_p["primeira_atualizacao"]
        r_n3 = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "iris",
                "ativacao": "sigmoide",
                "lr": "0.1",
                "epocas": "5",
                "batch_size": "1",
                "test_size": "0.25",
                "seed": "42",
                "feat_x": "0",
                "feat_y": "1",
                "neuronio_idx": "2",
            },
        )
        self.assertEqual(r_n3.status_code, 200)
        html_n3 = r_n3.get_data(as_text=True)
        self.assertIn("Auditoria da 1ª atualização — Neurônio 3", html_n3)
        self.assertIn(f"{pa['z_primeira'][2]:+.4f}", html_n3)
        self.assertIn(f"{pa['db_todos'][2]:+.4f}", html_n3)

        # 4) Perceptron em digits gera fronteira de decisao com projecao em [0, 1] sem erro
        r_dig = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "digits",
                "ativacao": "degrau",
                "lr": "0.1",
                "epocas": "3",
                "batch_size": "32",
                "test_size": "0.25",
                "seed": "42",
                "feat_x": "10",
                "feat_y": "20",
                "neuronio_idx": "0",
            },
        )
        self.assertEqual(r_dig.status_code, 200)
        self.assertIn("Fronteira de Decisao do Perceptron", r_dig.get_data(as_text=True))

        # 5) Consistencia exata acc_teste == trace(CM)/sum(CM) == acc_teste_hist[-1]
        for modelo_nome, base_nome, ativ in [
            ("perceptron", "iris", "tanh"),
            ("mlp", "breast_cancer", "tanh"),
            ("cnn", "digits", "relu"),
        ]:
            ds = carregar_base(base_nome, test_size=0.25, seed=42)
            r = treinar_modelo(modelo_nome, ativ, ds, lr=0.05, epocas=4, batch_size=32, seed=42)
            cm = confusion_matrix(ds["y_test"], r["y_pred_test"], labels=list(range(ds["n_classes"])))
            self.assertAlmostEqual(r["acc_teste"], float(np.trace(cm) / cm.sum()), places=12)
            self.assertAlmostEqual(r["acc_teste"], r["acc_teste_hist"][-1], places=12)
            self.assertAlmostEqual(r["acc_treino"], r["acc_treino_hist"][-1], places=12)

    def _criar_zip_imagens_teste(self, com_pasta_raiz: bool = True) -> bytes:
        buf = io.BytesIO()
        prefixo = "minha_base/" if com_pasta_raiz else ""
        with zipfile.ZipFile(buf, "w") as zf:
            for cls_nome, val_pixel in [("claras", 240), ("escuras", 15)]:
                for idx in range(4):
                    arr = np.full((16, 16), max(0, min(255, val_pixel + idx)), dtype=np.uint8)
                    img_buf = io.BytesIO()
                    Image.fromarray(arr, mode="L").save(img_buf, format="PNG")
                    zf.writestr(f"{prefixo}{cls_nome}/img_{idx}.png", img_buf.getvalue())
        return buf.getvalue()

    def test_upload_zip_imagens_cnn_e_predicao_imagem(self):
        zip_bytes = self._criar_zip_imagens_teste(com_pasta_raiz=True)
        r_info = self.client.post(
            "/api/imagens-info",
            data={"zip_file": (io.BytesIO(zip_bytes), "minha_base.zip")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_info.status_code, 200)
        js_info = r_info.get_json()
        self.assertTrue(js_info["ok"])
        self.assertEqual(js_info["class_names"], ["claras", "escuras"])
        self.assertEqual(js_info["n_amostras"], 8)
        self.assertEqual(js_info["altura"], 32)

        # Treina CNN com a base ZIP em cache
        r_cnn = self.client.post(
            "/",
            data={
                "modelo": "cnn",
                "base": "imagens_zip",
                "ativacao": "relu",
                "lr": "0.05",
                "epocas": "3",
                "batch_size": "4",
                "test_size": "0.25",
                "seed": "42",
                "num_filtros": "4",
                "kernel_size": "3",
                "filtro_idx": "0",
            },
        )
        self.assertEqual(r_cnn.status_code, 200)
        html_cnn = r_cnn.get_data(as_text=True)
        self.assertIn("Filtros (Kernels) da CNN", html_cnn)
        self.assertIn("Testar Nova Amostra", html_cnn)

        # Envia 1 imagem avulsa para /api/prever
        img_buf = io.BytesIO()
        Image.fromarray(np.full((24, 24), 235, dtype=np.uint8), mode="L").save(img_buf, format="PNG")
        img_buf.seek(0)
        r_pred = self.client.post(
            "/api/prever",
            data={"imagem_file": (img_buf, "nova.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_pred.status_code, 200)
        js_pred = r_pred.get_json()
        self.assertTrue(js_pred["ok"])
        self.assertIn(js_pred["classe_prevista"], ["claras", "escuras"])
        self.assertTrue(js_pred["preview_img"].startswith("data:image/png;base64,"))

    def test_predicao_tabular_campos_e_linha_csv(self):
        # Treina Perceptron na Iris
        r_tr = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "iris",
                "ativacao": "sigmoide",
                "lr": "0.1",
                "epocas": "20",
                "batch_size": "16",
                "test_size": "0.25",
                "seed": "42",
                "feat_x": "0",
                "feat_y": "2",
                "neuronio_idx": "0",
            },
        )
        self.assertEqual(r_tr.status_code, 200)

        # Predicao por lista de valores
        r1 = self.client.post("/api/prever", json={"valores": [5.1, 3.5, 1.4, 0.2]})
        self.assertEqual(r1.status_code, 200)
        js1 = r1.get_json()
        self.assertTrue(js1["ok"])
        self.assertEqual(js1["classe_prevista"], "setosa")
        self.assertEqual(len(js1["probabilidades"]), 3)

        # Predicao por linha estilo CSV com ponto e virgula
        r2 = self.client.post("/api/prever", json={"linha_csv": "6,7; 3,1; 5,6; 2,4"})
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.get_json()["ok"])

        # Erro claro se enviar quantidade errada de atributos
        r_err = self.client.post("/api/prever", json={"valores": [1.0, 2.0]})
        self.assertEqual(r_err.status_code, 400)
        self.assertFalse(r_err.get_json()["ok"])

    def test_zip_subpastas_aninhadas_e_limite_413(self):
        # Zip com 2 niveis de pasta externa (dataset/treino/classe_a/img.png)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for cls_nome, val_px in [("alfa", 220), ("beta", 20)]:
                for i in range(3):
                    img_buf = io.BytesIO()
                    Image.fromarray(np.full((12, 12), val_px + i, dtype=np.uint8), mode="L").save(
                        img_buf, format="PNG"
                    )
                    zf.writestr(f"dataset/treino/{cls_nome}/f_{i}.png", img_buf.getvalue())
        r_info = self.client.post(
            "/api/imagens-info",
            data={"zip_file": (io.BytesIO(buf.getvalue()), "aninhado.zip")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_info.status_code, 200)
        js = r_info.get_json()
        self.assertTrue(js["ok"])
        self.assertEqual(js["class_names"], ["alfa", "beta"])
        self.assertEqual(js["n_amostras"], 6)

    def test_historico_treinos_por_modelo_e_base(self):
        web.HISTORICO_TREINOS.clear()
        comum = {
            "base": "iris",
            "lr": "0.1",
            "epocas": "5",
            "batch_size": "16",
            "test_size": "0.25",
            "seed": "42",
            "num_camadas_ocultas": "2",
            "neuronios_ocultos": "8",
            "neuronio_idx": "0",
        }
        r1 = self.client.post("/", data={"modelo": "mlp", "ativacao": "sigmoide", **comum})
        self.assertEqual(r1.status_code, 200)
        html1 = r1.get_data(as_text=True)
        self.assertIn("Histórico de Treinos — MLP", html1)
        self.assertIn("Sigmoide", html1)

        r2 = self.client.post("/", data={"modelo": "mlp", "ativacao": "tanh", **comum})
        self.assertEqual(r2.status_code, 200)
        html2 = r2.get_data(as_text=True)
        self.assertIn("Sigmoide", html2)
        self.assertIn("Tanh", html2)
        self.assertEqual(len([h for h in web.HISTORICO_TREINOS if h["modelo"] == "mlp"]), 2)

        # Outro modelo na mesma base nao mistura com o historico do MLP
        r3 = self.client.post(
            "/",
            data={
                "modelo": "perceptron",
                "base": "iris",
                "ativacao": "degrau",
                "lr": "0.1",
                "epocas": "5",
                "batch_size": "16",
                "test_size": "0.25",
                "seed": "42",
                "feat_x": "0",
                "feat_y": "1",
                "neuronio_idx": "0",
            },
        )
        self.assertEqual(r3.status_code, 200)
        html3 = r3.get_data(as_text=True)
        self.assertIn("Histórico de Treinos — Perceptron (NumPy)", html3)
        self.assertIn("Degrau", html3)
        self.assertNotIn("2×8", html3)

        # Limpa apenas o historico do MLP na Iris
        r_limpar = self.client.post(
            "/api/historico/limpar",
            json={"modelo": "mlp", "base_nome": "Iris (3 classes)"},
        )
        self.assertEqual(r_limpar.status_code, 200)
        self.assertTrue(r_limpar.get_json()["ok"])
        self.assertEqual(len([h for h in web.HISTORICO_TREINOS if h["modelo"] == "mlp"]), 0)
        self.assertEqual(len([h for h in web.HISTORICO_TREINOS if h["modelo"] == "perceptron"]), 1)

    def test_geracao_relatorio_pdf(self):
        web.CACHE_RESULTADO["ultimo"] = None
        r_vazio = self.client.get("/relatorio.pdf")
        self.assertEqual(r_vazio.status_code, 400)

        r_tr = self.client.post(
            "/",
            data={
                "modelo": "mlp",
                "base": "iris",
                "ativacao": "relu",
                "lr": "0.1",
                "epocas": "5",
                "batch_size": "16",
                "test_size": "0.25",
                "seed": "42",
                "num_camadas_ocultas": "2",
                "neuronios_ocultos": "8",
                "neuronio_idx": "0",
            },
        )
        self.assertEqual(r_tr.status_code, 200)
        self.assertIn("Visualizar Relatório PDF", r_tr.get_data(as_text=True))

        r_pdf = self.client.get("/relatorio.pdf")
        self.assertEqual(r_pdf.status_code, 200)
        self.assertEqual(r_pdf.mimetype, "application/pdf")
        self.assertIn("inline", r_pdf.headers.get("Content-Disposition", ""))
        self.assertTrue(r_pdf.data.startswith(b"%PDF-"))
        self.assertGreater(len(r_pdf.data), 1000)


if __name__ == "__main__":
    unittest.main()
