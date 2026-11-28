# Aplicacao Flask para Redes Neurais (Perceptron, MLP e CNN)

Trabalho Integrador da disciplina **Aprendizado de Maquina (PEPAPRM)**.
Aplicacao web em Flask para treinar, comparar e inspecionar o ajuste de pesos e bias ao longo das epocas em tres arquiteturas:

- **Perceptron (NumPy puro)**: implementado sem `sklearn.linear_model.Perceptron`, com suporte a ativacoes `degrau` (regra classica), `sigmoide` e `tanh` (regra delta), classificacao binaria (1 neuronio) e multiclasse (um contra todos), fronteira de decisao em 2 atributos escolhidos e auditoria da 1a atualizacao para conferencia manual.
- **MLP (PyTorch)**: camadas ocultas configuraveis (1 a 4 camadas, 2 a 128 neuronios), ativacoes `sigmoide`, `tanh`, `ReLU` e `Leaky ReLU`, historico de pesos/bias de cada epoca e mapa de calor inicial vs. final vs. variacao.
- **CNN (PyTorch)**: arquitetura `Conv2d -> Ativacao -> MaxPool2d -> Densa` para imagens (`Digitos 8x8`), com numero de filtros (2 a 16) e kernel (`3x3` ou `5x5`) configuraveis, alem da visualizacao dos filtros (kernels) antes e depois do treino.

## Estrutura do projeto

```text
perceptron-mlp-cnn/
├── app.py                  # Rotas Flask (GET/POST / e POST /api/csv-colunas)
├── dados.py                # Carregamento e pre-processamento sem vazamento de dados
├── modelos.py              # PerceptronNumPy, MLPTorch, CNNTorch e validacoes
├── graficos.py             # Graficos Matplotlib convertidos para base64
├── templates/
│   └── index.html          # Interface web e formulario de configuracao
├── static/
│   └── style.css           # Estilos da aplicacao
├── tests/
│   └── test_app.py         # Testes automatizados (dados, modelos, rotas e erros)
├── requirements.txt
└── README.md
```

## Instalacao e execucao (maquina limpa)

Crie e ative um ambiente virtual Python (3.10+ recomendado), instale as dependencias e inicie o servidor:

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Depois, abra o navegador em: **http://127.0.0.1:5000**

## Como usar

1. **Modelo e ativacao**: escolha `Perceptron`, `MLP` ou `CNN` e selecione uma funcao de ativacao compativel (por exemplo, `degrau` nao e permitida no MLP por ter derivada nula).
2. **Base de dados**:
   - Embutidas: `Iris`, `Cancer de mama (Breast Cancer)` e `Digitos 8x8 (load_digits)`.
   - **Base exclusiva CSV**: selecione `Base exclusiva CSV (Upload)` e envie o arquivo `.csv` (atributos numericos e classe na ultima coluna; separador `,` ou `;` detectado automaticamente). O servidor mantem o CSV em memoria para que voce possa alternar entre Perceptron, MLP e hiperparâmetros sem precisar reiniciar ou reenviar a cada teste.
3. **Analise dos parametros**: apos clicar em **Treinar e Analisar Rede**, a pagina exibe as metricas, matriz de confusao, curvas de perda/acuracia, tabela e grafico de trajetoria dos pesos e do bias (epoca 0 ate a final, com `Δ total`), norma L2 da variacao dos pesos por camada, fronteira de decisao (Perceptron), mapa de calor dos pesos (MLP) e filtros antes/depois (CNN).

## Executar os testes automatizados

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
