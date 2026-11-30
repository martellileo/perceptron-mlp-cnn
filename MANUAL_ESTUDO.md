# Manual de Estudo e Guia de Apresentação — Perceptron, MLP e CNN

Este guia reúne toda a base teórica, o significado prático de cada controle da interface **NeuroLab**, o funcionamento interno do código e um **roteiro cronometrado de 10 minutos + perguntas clássicas de arguição** para você dominar a apresentação.

---

## 1. Visão Geral: A Evolução entre os 3 Modelos

A ideia central do trabalho não é apenas olhar a acurácia final, mas **enxergar como a rede aprende por dentro** ajustando pesos ($W$) e viés/bias ($b$) época após época.

```mermaid
flowchart LR
    A["Perceptron (NumPy puro)<br/>Sem camada oculta"] -->|"Adiciona camadas ocultas<br/>+ Backpropagation"| B["MLP (PyTorch)<br/>1 a 4 camadas densas"]
    B -->|"Troca pesos densos por<br/>kernels 2D deslizantes"| C["CNN (PyTorch)<br/>Convolução + Pooling + Densa"]
```

| Característica | Perceptron | MLP (Multicamadas) | CNN (Convolucional) |
| :--- | :--- | :--- | :--- |
| **Estrutura** | Entrada ligada direto à saída (1 camada de pesos) | Entrada $\to$ Camadas Ocultas $\to$ Saída | Imagem 2D $\to$ Filtros (Kernels) $\to$ Pooling $\to$ Camada Densa |
| **O que consegue separar?** | Apenas problemas **linearmente separáveis** (retas / hiperplanos) | Problemas **não lineares** (curvas e regiões complexas, como XOR) | Padrões **espaciais/visuais** em imagens (bordas, cantos, curvas) |
| **Como foi feito no projeto?** | **NumPy puro** do zero ([modelos.py](modelos.py#L98-L294)) | **PyTorch** `nn.Linear` ([modelos.py](modelos.py#L309-L454)) | **PyTorch** `nn.Conv2d` + `MaxPool2d` ([modelos.py](modelos.py#L457-L596)) |
| **Bases aceitas** | Tabulares (`Iris`, `Câncer`, `CSV`) e `Dígitos` achatado | Tabulares (`Iris`, `Câncer`, `CSV`) e `Dígitos` achatado | **Apenas imagens** (`Dígitos 8×8`) |
| **Visualização exclusiva** | Reta da **Fronteira de Decisão 2D** + Auditoria da 1ª atualização | **Mapa de Calor** dos pesos (`Inicial × Final × ΔW`) | **Filtros (Kernels)** como imagens antes e depois do treino |

---

## 2. O que Acontece Dentro de um Neurônio? (Pesos, Bias, $\Delta$ e Norma)

Todo neurônio artificial faz **duas contas simples**:

1. **Soma ponderada (potencial linear $z$):** multiplica cada atributo de entrada $x_j$ pelo seu peso $w_j$ e soma o bias $b$:
   $$z = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b = \sum_{j=1}^{d} w_j x_j + b$$
2. **Ativação ($y$):** passa $z$ por uma função de ativação $f(z)$:
   $$y = f(z)$$

### Como interpretar cada número na tabela e nos gráficos da aplicação?
- **Peso positivo ($w_j > 0$):** quando esse atributo é alto na amostra, ele **empurra o neurônio para ativar** (aumenta a chance daquela classe).
  - *Exemplo real na sua base `dados_rpg_teste.csv`:* no neurônio da classe **Guerreiro**, o peso de `forca` termina fortemente positivo (`+1,33`), porque força alta é assinatura de Guerreiro.
- **Peso negativo ($w_j < 0$):** quando esse atributo é alto, ele **inibe o neurônio** (afasta daquela classe).
  - *Exemplo real:* no neurônio de **Guerreiro**, o peso de `carisma` fica negativo (`-1,10`), diferenciando Guerreiro de **Paladino** (que também tem força alta, mas carisma alto!).
- **Peso próximo de zero ($w_j \approx 0$):** o atributo tem pouca relevância para decidir aquela classe (como `nivel`, que varia em todas as classes de RPG).
- **Bias ($b$):** funciona como o **limiar base** do neurônio (onde a reta corta os eixos quando $x = 0$). Na nossa base de RPG com 11 classes (esquema *um-contra-todos*), cada classe só aparece em ~9% das amostras; por isso o bias dos neurônios de saída fica **negativo** (ex.: `-2,64` na sigmoide), dizendo: *"na dúvida, não dispare para esta classe a menos que os atributos certos estejam bem altos"*.
- **Linha `Δ total` ($\Delta = \text{Final} - \text{Inicial}$):** mostra **quanto e em qual direção** a rede precisou mexer naquele parâmetro desde o sorteio aleatório (época 0) até o fim do treino.
- **Gráfico da Norma da Variação ($\|\Delta W\|_2 = \|W^{(t)} - W^{(t-1)}\|_2$):** mede o **"tamanho do passo total"** que uma camada inteira deu naquela época:
  - Se a curva começa alta e **cai suavemente até perto de zero**, a rede **convergiu** (os pesos estabilizaram).
  - Se a curva **continua alta e tremendo/subindo e descendo** até o fim, a rede **não convergiu ou está oscilando** (típico da função `degrau` em dados não separáveis ou de taxa de aprendizado alta demais como $\eta = 1{,}0$).
  - Se a curva é **quase zero desde o início**, o aprendizado está travado (*vanishing gradient* na `sigmoide` profunda ou taxa $\eta = 0{,}001$ minúscula).

> [!TIP]
> **Frase de ouro para falar na apresentação:** *"Olhar só a acurácia diz SE a rede acertou; olhar a trajetória dos pesos e a norma $\|\Delta W\|_2$ mostra COMO ela aprendeu, quais atributos ela valorizou e se o treinamento realmente estabilizou."*

---

## 3. Os 3 Modelos em Detalhe

### 3.1 Perceptron (Implementado do Zero em NumPy)
Código: `PerceptronNumPy` em [modelos.py](modelos.py#L98-L294).

- **Sem camadas ocultas:** liga diretamente os atributos de entrada aos neurônios de saída.
- **Binário vs. Multiclasse:**
  - **2 classes** (ex.: *Câncer de mama*): usa **1 único neurônio** de saída (`n_out = 1`). Se a saída passa do limiar (`0,5` em degrau/sigmoide ou `0,0` em tanh), prevê classe 1; senão, classe 0.
  - **Mais de 2 classes** (ex.: *Iris* com 3 classes ou *RPG* com 11 classes): usa a estratégia **Um-Contra-Todos (*One-vs-Rest*)**, criando **1 neurônio de saída para cada classe** (`W` tem formato `11 × 7`). Na hora de prever, vence a classe cujo neurônio produziu a **maior saída** (`argmax`).
- **Duas regras de atualização:**
  1. **Com `degrau` (Regra Clássica do Perceptron):** como a derivada do degrau é zero, usa-se diretamente o erro bruto $e = t - y$:
     $$w \leftarrow w + \eta (t - y) x, \qquad b \leftarrow b + \eta (t - y)$$
     Se acertou ($t = y$), o erro é zero e nada muda; se errou, dá um "puxão" brusco nos pesos. Quando as classes se misturam, ele nunca para de mexer nos pesos (oscila).
  2. **Com `sigmoide` ou `tanh` (Regra Delta / Gradiente do Erro Quadrático):** minimiza $L = \frac{1}{2}(t - y)^2$ usando a derivada $f'(z)$:
     $$\delta = (t - y) \cdot f'(z), \qquad w \leftarrow w + \eta \, \delta \, x, \qquad b \leftarrow b + \eta \, \delta$$
     Como $(t - y)$ e $f'(z)$ são contínuos, os passos diminuem conforme o erro cai, gerando curvas suaves.
- **Fronteira de Decisão 2D (RF10):** um neurônio decide na linha onde $z = 0$. Escolhendo dois atributos ($x_i$ e $x_j$) e fixando os demais na média do treino ($0$ nos dados padronizados), a fronteira é uma **reta**:
  $$w_i x_i + w_j x_j + b = 0 \implies x_j = -\frac{w_i x_i + b}{w_j}$$
  No gráfico da aplicação ([graficos.py](graficos.py#L434-L562)), você vê essa reta saindo da posição aleatória na **época 0** e girando/deslocando nas **épocas 1, 5 e final** até separar os pontos!

---

### 3.2 MLP — Perceptron Multicamadas (PyTorch)
Código: `MLPTorch` em [modelos.py](modelos.py#L309-L454).

- **Por que existe?** Uma única camada só traça retas/hiperplanos. Problemas como o XOR ou classes de RPG que compartilham atributos exigem **combinações não lineares** de atributos.
- **Como funciona?** Empilha 1 a 4 **camadas ocultas** (`Linear -> Ativação`) antes da camada de saída. Cada neurônio oculto aprende um "detector intermediário" (ex.: *"força alta E carisma baixo"*), e a camada seguinte combina esses detectores.
- **Treinamento:** usa função de perda **Cross-Entropy** (`nn.CrossEntropyLoss`, que já aplica *Softmax* internamente nas pontuações de saída para gerar probabilidades que somam 1) + otimizador **SGD** (*Stochastic Gradient Descent*) via **Backpropagation** (regra da cadeia propagando o erro de trás para frente).
- **Mapa de Calor (`Inicial × Final × ΔW`):** mostra a matriz inteira da 1ª camada oculta (linhas = neurônios ocultos, colunas = atributos de entrada). Na época 0 as cores são pálidas (pesos pequenos aleatórios); na época final e no painel $\Delta W$, surgem blocos vermelhos (positivos) e azuis (negativos) intensos mostrando como cada neurônio se especializou em atributos diferentes.

> [!IMPORTANT]
> **Pergunta obrigatória do enunciado (Seção 5): Por que o `degrau` NÃO funciona no MLP?**
> Porque o MLP treina as camadas ocultas pela **regra da cadeia (backpropagation)**, que multiplica as derivadas $f'(z)$ de camada em camada. A função degrau é constante antes e depois do zero, então sua derivada vale **$0$ em todo $z \neq 0$** (e não existe em $z = 0$). Multiplicar por zero zera todo o gradiente das camadas ocultas, e os pesos **nunca saem do lugar**. Além disso, se usássemos função identidade (sem não linearidade), várias camadas lineares colapsariam matematicamente em uma única matriz ($W_2(W_1 x) = W' x$).

---

### 3.3 CNN — Rede Neural Convolucional (PyTorch)
Código: `CNNTorch` em [modelos.py](modelos.py#L457-L596).

- **Por que usar CNN em imagens?** Se achatarmos uma imagem $8\times 8$ num vetor de 64 números (como fazemos no Perceptron/MLP), perdemos a noção de **vizinhança 2D** (qual pixel está em cima, embaixo ou ao lado de qual).
- **Pipeline exato da nossa CNN:**
  ```mermaid
  flowchart LR
      I["Imagem 1×8×8<br/>Pixels em [0, 1]"] --> C["Conv2d (F filtros k×k)<br/>Ex.: 6 filtros 3×3 -> 6×6×6"]
      C --> A["Ativação<br/>ReLU / Tanh / etc."]
      A --> P["MaxPool2d (2×2)<br/>Reduz pela metade -> 6×3×3"]
      P --> FL["Flatten<br/>Vetor de 54 valores"]
      FL --> D["Camada Densa + Softmax<br/>10 classes (dígitos 0 a 9)"]
  ```
- **O que é um Filtro / Kernel?** É uma pequena matriz de pesos ($3\times 3 = 9$ pesos, ou $5\times 5 = 25$ pesos) que **desliza** sobre toda a imagem calculando produtos escalares locais. Os **mesmos 9 pesos** são compartilhados na imagem inteira!
- **O que faz o `MaxPool2d(2×2)`?** Pega o maior valor de cada janelinha $2\times 2$, reduzindo o tamanho espacial pela metade ($6\times 6 \to 3\times 3$), diminuindo o custo computacional e dando tolerância a pequenos deslocamentos do dígito.
- **Como interpretar a imagem dos Filtros Antes vs. Depois (RF11)?**
  - **Linha 1 (`Inicial - Ép. 0`):** quadradinhos pálidos sem padrão (ruído uniforme sorteado na inicialização).
  - **Linha 2 (`Final`) e Linha 3 (`Variação Δ`):** cores fortes (**vermelho = peso positivo**, que ativa onde há traço branco do dígito; **azul = peso negativo**, que penaliza traço naquela posição).
  - Quando você vê uma linha vermelha em cima e azul embaixo (como no Filtro 3 do nosso relatório), a rede aprendeu sozinha um **detector de borda horizontal**! Coluna vermelha de um lado e azul do outro = **detector de borda vertical**; diagonal vermelha = **traço inclinado/curva** (essencial para distinguir `0`, `1`, `7`, `8`).

---

## 4. Guia Rápido das 5 Funções de Ativação

| Função | Fórmula | Intervalo de Saída | Derivada Máxima | Comportamento Prático | Onde usar no App |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Degrau** | $1 \text{ se } z \ge 0,\; 0 \text{ se } z < 0$ | $\{0, 1\}$ | $0$ ($z \neq 0$) | Decisão seca binária; oscila quando classes se sobrepõem; não permite backprop | Só **Perceptron** |
| **Sigmoide** | $\frac{1}{1 + e^{-z}}$ | $(0, 1)$ | $0{,}25$ (em $z=0$) | Suave, ótima como probabilidade; porém satura nas pontas e tem **gradiente fraco** em redes profundas (*partida lenta*) | Perceptron, MLP, CNN |
| **Tanh** | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, +1)$ | $1{,}0$ (em $z=0$) | **Centrada em zero** e com derivada até $4\times$ maior que a sigmoide $\to$ converge muito mais rápido nas primeiras épocas! *(No Perceptron, codifica alvos em $\{-1, +1\}$)* | Perceptron, MLP, CNN |
| **ReLU** | $\max(0, z)$ | $[0, +\infty)$ | $1{,}0$ (p/ $z > 0$) | Simples, rápida e **não satura para valores positivos** (evita *vanishing gradient*). Ponto de atenção: se $z \le 0$ sempre, o neurônio "morre" (*dying ReLU*) | MLP e CNN |
| **Leaky ReLU** | $z \text{ se } z > 0,\; 0{,}01z \text{ se } z \le 0$ | $(-\infty, +\infty)$ | $1{,}0$ (e $0{,}01$ p/ $z<0$) | Igual à ReLU na parte positiva, mas deixa um pequeno vazamento ($0{,}01$) na negativa para nenhum neurônio "morrer" | MLP e CNN |

---

## 5. O que Faz Cada Campo do Formulário (Hiperparâmetros)

### Hiperparâmetros Gerais
1. **Taxa de aprendizado ($\eta$ / `lr`):** controla o **tamanho do passo** na atualização dos pesos ($\Delta W = -\eta \nabla L$).
   - *Muito baixa (`0,001`):* passos minúsculos (`||ΔW||` quase zero), a perda quase não desce em 50 épocas (subajuste / lentidão).
   - *Equilibrada (`0,05` a `0,1`):* perda cai rápido e estabiliza com boa acurácia de teste.
   - *Muito alta (`1,0`):* o modelo "pula" de um lado para o outro do vale do erro (*overshooting*), gerando picos dente-de-serra na perda e derrubando a acurácia.
2. **Épocas (`epocas`):** quantas vezes a rede percorre o **conjunto de treino inteiro** (limitado a `200` no Perceptron/MLP e `30` na CNN para não travar a requisição web). Poucas épocas = subajuste (*underfitting*); épocas demais no MLP = treino sobe muito e perda de teste começa a subir (*overfitting* / sobreajuste).
3. **Tamanho do lote (`Tam. lote` / `batch_size`):** quantas amostras a rede olha antes de atualizar os pesos uma vez:
   - `Tam. lote = 1` (*SGD estocástico puro*): atualiza a cada única amostra — ideal para a **Auditoria Manual (Seção 7.1)**!
   - `Tam. lote = 16` ou `32` (*Mini-batch*): tira a média do gradiente no lote, deixando o treino muito mais rápido e menos ruidoso.
4. **Proporção de teste (`test_size`):** fração separada para avaliar generalização em dados **nunca vistos** no treino (padrão `0,25` = 25% teste e 75% treino, usando *split estratificado* para manter a mesma proporção de classes nos dois lados).
5. **Semente (`Seed`):** fixa o gerador de números aleatórios (`seed = 42`) tanto na divisão treino/teste quanto no sorteio inicial dos pesos na época 0 e na ordem de embaralhamento dos lotes. **Garante comparação justa**: se você mudar só a ativação mantendo `seed = 42`, os dois modelos partem exatamente da mesma divisão de dados e mesma semente inicial!

> [!WARNING]
> **Ponto que vale nota alta (RF5 — Sem Vazamento de Dados / *Data Leakage*):**
> Em [dados.py](dados.py#L140-L149), primeiro dividimos `X_train` e `X_test`, e calculamos a média $\mu$ e o desvio-padrão $\sigma$ **exclusivamente sobre `X_train`**. Depois aplicamos $(X - \mu)/\sigma$ tanto no treino quanto no teste. Se calculássemos média e desvio na base inteira antes de dividir, informações do conjunto de teste "vazariam" para o treino!

### Parâmetros Específicos de Cada Arquitetura
- **No Perceptron:**
  - `Atributo X` e `Atributo Y`: escolhem quais 2 colunas serão os eixos do gráfico da Fronteira de Decisão 2D (o sistema bloqueia se você escolher o mesmo atributo nos dois eixos).
  - `Neurônio de saída a inspecionar`: escolhe qual classe (de `0` até `K-1`) terá seus pesos detalhados na tabela, no gráfico de evolução e na fronteira de decisão.
- **No MLP:**
  - `Camadas ocultas (1 a 4)`: profundidade da rede. Mais camadas criam representações mais abstratas, mas se usar `sigmoide` com muitas camadas o gradiente enfraquece.
  - `Neurônios / camada (2 a 128)`: largura de cada camada oculta (capacidade de memória/representação da rede).
  - `Neurônio da 1ª camada oculta`: qual linha da 1ª camada oculta será mostrada época a época na tabela e no gráfico de trajetória.
- **Na CNN:**
  - `Filtros (2 a 16)`: quantos detectores visuais diferentes a camada convolucional vai aprender em paralelo.
  - `Tamanho do kernel (3×3 ou 5×5)`: tamanho da janela deslizante. Em imagens pequenas $8\times 8$, `3×3` captura traços finos locais (sobra mapa $6\times 6 \to$ pool $3\times 3$), enquanto `5×5` olha mais da metade da imagem de uma vez (mapa $4\times 4 \to$ pool $2\times 2$).
  - `Filtro (0 = 1º)`: qual filtro terá seus 9 (ou 25) pesos + bias exibidos na tabela de evolução por época.

---

## 6. Como o Código Está Organizado (Caso o Professor Peça para Abrir o Código)

- **[app.py](app.py):** servidor Flask. Possui duas rotas:
  - `GET /` e `POST /` ([app.py](app.py#L192-L433)): recebe o formulário, valida hiperparâmetros e combinações proibidas (RF12), mantém o CSV em memória (`CACHE_CSV`) para não exigir reupload nem reinício do servidor (RF2), chama o treino, monta as tabelas com `Δ total` e renderiza a página.
  - `POST /api/csv-colunas` ([app.py](app.py#L162-L189)): valida o CSV assim que você solta o arquivo na tela e devolve os nomes das colunas via JSON para preencher os seletores de atributos X e Y na hora.
- **[dados.py](dados.py):** carrega `iris`, `breast_cancer`, `digits` e faz o parser inteligente do CSV (detecta `,` ou `;`, UTF-8 ou Latin-1, valida que todos os atributos são numéricos finitos e codifica os nomes das classes com `LabelEncoder`), aplicando `train_test_split` estratificado e padronização sem vazamento.
- **[modelos.py](modelos.py):** guarda `ATIVACOES_PERMITIDAS`, `LIMITE_EPOCAS`, `validar_parametros_treino` e as três classes (`PerceptronNumPy`, `MLPTorch`, `CNNTorch`). Todas salvam um **snapshot na época 0** antes do laço de treino e um novo snapshot ao final de cada época.
- **[graficos.py](graficos.py):** usa `matplotlib.use("Agg")` (modo sem janela gráfica para não travar threads do Flask no Windows), gera os 7 gráficos em PNG na memória (`io.BytesIO`), converte para string `data:image/png;base64,...` e fecha a figura com `plt.close(fig)` no `finally`.
- **[index.html](templates/index.html), [style.css](static/style.css) e [app.js](static/app.js):** interface responsiva 100% offline (com presets de 1 clique, modal *Guia Rápido*, avisos educativos RF12 e zoom *lightbox* nos gráficos).

---

## 7. Roteiro Prático para os 10 Minutos de Apresentação

Antes de começar, deixe o servidor rodando (`.\.venv\Scripts\python.exe app.py`) com `http://127.0.0.1:5000` aberto no navegador e o arquivo `dados_rpg_teste.csv` fácil na pasta do projeto.

### Minuto 0–2: Apresentação da Interface, Base Exclusiva e RF12
1. Mostre brevemente o menu superior, o botão **Guia Rápido** e explique a sua base exclusiva (`dados_rpg_teste.csv`: 3.000 personagens de RPG, 7 atributos de ficha — nível, força, destreza, constituição, inteligência, sabedoria e carisma — para prever **11 classes**).
2. Selecione **CSV exclusivo** e arraste `dados_rpg_teste.csv` (mostre que a interface lê na hora as 3.000 amostras, 7 atributos e 11 classes e guarda em cache sem reiniciar o servidor).
3. **Demonstre o RF12 em 15 segundos:** clique em `MLP` e na pill `Degrau` (mostre o aviso educativo e clique em Treinar para exibir o banner vermelho explicando a derivada nula!).

### Minuto 2–5: Perceptron na Base Exclusiva + Interpretação de Pesos e Fronteira
1. Configure **Perceptron** + `CSV exclusivo` + `Tanh` (ou `Sigmoide`), `Taxa = 0.1`, `Épocas = 50`, `Tam. lote = 32`, `Atributo X = forca`, `Atributo Y = carisma`, `Neurônio = 5` (*Guerreiro*, pois em ordem alfabética `0=Bardo, 1=Bruxo, 2=Clérigo, 3=Druida, 4=Feiticeiro, 5=Guerreiro`). Clique em **Treinar**.
2. Aponte para os **KPIs** (~66,9% no teste com Tanh / ~65,1% com Sigmoide; se testar `Degrau`, mostre como cai para ~51% e a norma `||ΔW||` fica oscilando!).
3. Role até **Ajuste de Pesos e Bias (RF9)** — *este é o coração da nota (2,0 pts)*:
   - Mostre a época `0` (pesos sorteados e bias `0,0000`), as épocas intermediárias e a linha **`Δ total`**.
   - Interprete em voz alta: *"Vejam que no neurônio de Guerreiro o peso de Força subiu forte (positivo) e o de Carisma ficou negativo, enquanto na curva de norma `||ΔW||` os passos começam grandes na época 1 e caem até estabilizar."*
4. Mostre a **Fronteira de Decisão (RF10)** com as retas das épocas `0, 1, 5 e 50` girando até separar os pontos, e abra o acordeão **Auditoria da 1ª atualização** mencionando que com `Tam. lote = 1` ela bate até a 4ª casa decimal com o cálculo feito à mão no relatório.

### Minuto 5–8: MLP na Base Exclusiva (Comparação com Perceptron e Ativações)
1. Troque apenas o modelo para **MLP** (note que o CSV continua em cache sem precisar reenviar!), `Camadas ocultas = 2`, `Neurônios = 32`, `Tanh` (ou `ReLU`), `50 épocas`, `Taxa = 0.1`, `Lote = 32`. Clique em **Treinar**.
2. Destaque:
   - O treino sobe para ~74%–78% e o teste vai para ~67,3%–67,9%, superando o Perceptron porque combina atributos de forma não linear.
   - Explique na **Matriz de Confusão** por que não vai a 99%: classes como *Patrulheiro/Monge* e *Bruxo/Feiticeiro/Bardo* têm distribuições de atributos naturalmente sobrepostas na base.
   - Mostre a **Norma por Camada** (as 2 camadas ocultas + camada de saída aprendendo juntas) e clique para ampliar o **Mapa de Calor (`Inicial × Final × ΔW`)** mostrando a especialização dos 32 neurônios nos 7 atributos.

### Minuto 8–10: CNN em Dígitos 8×8 e Fechamento
1. Clique no experimento rápido **"Dígitos + CNN"** (ou selecione `CNN` + `Dígitos 8×8` + `ReLU`, `6 filtros 3×3`, `15 épocas`, `Taxa = 0.05`) e treine (~1 a 2 segundos).
2. Mostre a acurácia alta (~95% no teste) e amplie no lightbox a figura **Filtros (Kernels) da CNN (RF11)**:
   - Compare a linha **Inicial (Ép. 0)** (quase branca/ruído fraco) com a linha **Final** e **Variação (Δ)**: aponte como os filtros criaram padrões claros de vermelho (positivo) e azul (negativo) para detectar bordas horizontais, verticais e curvas dos dígitos!

---

## 8. Perguntas Clássicas de Arguição (e Como Responder na Ponta da Língua)

1. **"Por que você padronizou os dados usando só a média e o desvio do treino, e não da base inteira?"**
   - *Resposta:* Para evitar **vazamento de dados (*data leakage*)**. O conjunto de teste representa dados futuros nunca vistos; se usarmos a média/desvio dele na padronização, informação estatística do teste vaza para o treinamento e infla artificialmente a métrica.

2. **"Por que o Perceptron não usa `sklearn.linear_model.Perceptron`?"**
   - *Resposta:* Porque a classe pronta do scikit-learn usa apenas limiar fixo (degrau), não permite trocar a ativação para sigmoide ou tanh com regra delta nem guardar cópias de `W` e `b` ao fim de cada época para inspecionar a trajetória. Implementamos do zero em NumPy.

3. **"Como o seu Perceptron resolve 11 classes na base de RPG se um neurônio só separa 2 lados?"**
   - *Resposta:* Usamos **1 neurônio de saída por classe** (estratégia *Um-Contra-Todos* / *One-vs-Rest*). Na nossa base de 11 classes e 7 atributos, a matriz $W$ tem formato $11 \times 7$ e $b$ tem 11 valores. Cada neurônio aprende a reconhecer uma classe contra as outras 10, e na predição escolhemos a classe do neurônio de maior saída (`argmax`).

4. **"Por que na Questão 1 a perda MSE da `tanh` deu ~0,18 enquanto a da `sigmoide` deu ~0,048, mesmo a `tanh` tendo acurácia maior?"**
   - *Resposta:* Excelente pegadinha! Na `sigmoide` os alvos são $\{0, 1\}$ (distância = 1); na `tanh` os alvos são $\{-1, +1\}$ (distância = 2). Como o erro é elevado ao quadrado no MSE, dobrar a escala multiplica a perda quadrática por $2^2 = 4$. Dividindo $0{,}1807$ por $4$, dá $0{,}0452$ — ou seja, na mesma escala a `tanh` teve perda **menor** e acurácia **maior**!

5. **"Por que a `sigmoide` demorou muito mais para engrenar no MLP do que a `tanh` e a `ReLU`?"**
   - *Resposta:* Pela derivada máxima: na sigmoide, $\max \sigma'(z) = 0{,}25$. Ao atravessar duas camadas ocultas na retropropagação, o gradiente é multiplicado por fatores $\le 0{,}25$, ficando muito pequeno nas primeiras épocas (*vanishing gradient* — na época 1 a norma $\|\Delta W_1\|$ foi só `0,057`, contra `0,80` na `tanh` e `0,62` na `ReLU`, que têm derivada até `1,0`).

6. **"No cálculo manual (Seção 7.1), por que deu uma diferença na 5ª casa decimal em relação ao app?"**
   - *Resposta:* Apenas por **arredondamento intermediário**: no cálculo manual arredondamos $x$, $z$, $y$, $\sigma'(z)$ e $\delta$ em 4 casas decimais a cada passo, enquanto o Python/NumPy calcula tudo em ponto flutuante IEEE-754 de 64 bits (`float64`, ~15–17 dígitos significativos). O desvio máximo foi menor que $10^{-4}$, provando que a fórmula implementada é idêntica.

7. **"Por que o MLP não chegou a 95% de acurácia na base de RPG como chegou na Iris ou Câncer de mama?"**
   - *Resposta:* Porque na base de RPG existe **sobreposição real (erro de Bayes)** entre classes parecidas: por exemplo, um personagem com Carisma 18 e Destreza 14 pode ser legitimamente tanto *Bardo* quanto *Feiticeiro* ou *Bruxo* nos dados. O MLP ganha quase +10 p.p. no treino sobre o Perceptron e vence no teste (~67,9% vs ~66,9%), mas se treinarmos épocas demais ele começa a decorar ruído (*overfitting*).

8. **"O que aconteceria no MLP se tirássemos todas as funções de ativação (deixando linear/identidade)?"**
   - *Resposta:* Todas as camadas ocultas colapsariam matematicamente em uma única transformação linear ($W_3(W_2(W_1 x)) = W_{\text{eq}} x$), voltando a ter o mesmo poder de um Perceptron de camada única (só conseguiria traçar fronteiras lineares).

9. **"Por que a CNN não aceita a base Iris ou o CSV de RPG?"**
   - *Resposta:* Porque a convolução 2D desliza um kernel bidimensional explorando correlação espacial entre pixels vizinhos (cima/baixo/lados). Em bases tabulares a ordem das colunas é arbitrária e não existe vizinhança 2D espacial; por isso o sistema valida e exibe mensagem clara de erro (RF12).

10. **"O que significam as cores azul e vermelho nas imagens dos filtros da CNN?"**
    - *Resposta:* Usamos escala divergente centrada em zero (`RdBu_r`): **branco** é peso próximo de zero, **vermelho** é peso positivo (excita o mapa de características quando há pixel claro do dígito ali) e **azul** é peso negativo (inibe quando há pixel claro ali). A combinação de vermelho de um lado e azul do outro forma um detector de borda ou contraste direcional!
