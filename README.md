
# Projeto de análise de risco cardiovascular

O projeto compara duas abordagens sobre a mesma base:

1. **DEA BCC orientada a outputs**, uma análise multicritério sem treinamento de
   classificador. Cada paciente é uma DMU, tem uma entrada constante (`1`) e duas
   saídas de risco: idade e um índice clínico/comportamental. A fronteira é ajustada
   apenas nos pacientes de treino. O alvo `cardio` não entra na DEA; é usado para
   calibrar o limiar de classificação com scores out-of-fold do treino e para medir
   o desempenho no teste.
2. **Aprendizado de máquina supervisionado**, com Random Forest, SVM com kernel RBF,
   aproximação RBF (Nystroem + regressão logística) e duas MLPs para comparação:
   a arquitetura original com 64 neurônios e a compacta com duas camadas ocultas
   (32 e 16 neurônios, 48 no total). A aproximação RBF é identificada como tal e não
   é apresentada como uma rede RBF exata. Escalonamento é aplicado dentro dos
   pipelines que precisam dele.

A divisão treino/teste é estratificada (padrão 80/20). A validação cruzada de cinco
partes serve somente para obter scores de treino sem auto-referência na calibração
do limiar DEA. O conjunto de teste permanece separado até a avaliação. Não se aplica
SMOTE por padrão: a distribuição das classes é registrada para conferir o equilíbrio
e evitar criar observações sintéticas desnecessárias. Random Forest, SVM e RBF usam
pesos de classe; a MLP é treinada sem reponderação.

## 1. Preparar a base

Baixe `cardio_train.csv` na página [Cardiovascular Disease dataset no Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
e coloque o arquivo em `data\cardio_train.csv`. O CSV original usa `;` como separador.
O código não tenta autenticar nem baixar arquivos do Kaggle.

O pré-processamento remove registros com valores ausentes/inválidos e aplica limites
de plausibilidade para idade, altura, peso e pressão arterial. A quantidade removida
é exibida e registrada no relatório. As regras não usam `cardio`.

## 2. Instalar e executar

### Windows / PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\projeto.py
```

Para informar caminhos diferentes:

```powershell
python .\projeto.py --data .\data\cardio_train.csv --output-dir .\resultados --test-size 0.2 --seed 42
```

### Linux

No Ubuntu/Debian, instale o Python e o suporte a ambientes virtuais, caso ainda
não estejam disponíveis:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip
```

Na raiz do projeto, crie e ative um ambiente virtual e instale as dependências:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Com `data/cardio_train.csv` na pasta `data/`, execute:

```bash
python projeto.py
```

Para usar caminhos ou parâmetros diferentes:

```bash
python projeto.py --data data/cardio_train.csv --output-dir resultados --test-size 0.2 --seed 42
```

## 3. Resultados e métricas

O programa mostra e salva, para DEA e cada classificador:

- acurácia e acurácia balanceada;
- precisão, sensibilidade (recall), especificidade e F1;
- ROC-AUC e average precision.

Os arquivos ficam em `resultados\`:

- `metricas.csv`: tabela comparativa no conjunto de teste;
- `predicoes_teste.csv`: classe real, score e classe prevista de cada método;
- `comparacao.png`: curvas ROC e comparação das métricas;
- `relatorio.txt`: parâmetros, contagens e resultados em texto.

Scores de DEA são relativos à fronteira de treino e podem ultrapassar 1 para pontos
fora dessa fronteira. O score do SVM é a margem de decisão (não uma probabilidade
calibrada). O limiar DEA é escolhido no treino maximizando sensibilidade +
especificidade; as previsões dos classificadores usam seus limiares padrão.

## 4. Testes automatizados

```powershell
python -m unittest .\test_projeto.py
```

O uso é acadêmico. Os modelos não substituem avaliação médica, diagnóstico ou
decisão clínica.

## Organização do código

- `projeto.py`: execução da análise e interface de linha de comando;
- `data_processing.py`: leitura, validação e preparação dos dados;
- `dea.py`: cálculo da fronteira e scores DEA;
- `models.py`: arquiteturas e classificadores;
- `evaluation.py`: métricas e gráfico ROC.

## Referências metodológicas

- LOTUFO, P. A. **O escore de risco de Framingham para doenças cardiovasculares**.
  Artigo fornecido em [scardoso,+08-escore.pdf](./pdfs/scardoso,+08-escore.pdf).
  O escore Framingham original não é calculado: esta base não contém colesterol
  total e HDL em valores laboratoriais, tratamento da hipertensão nem diagnóstico
  de diabetes. As categorias `cholesterol` e `gluc` não substituem essas variáveis;
  inventar conversões produziria uma estimativa clínica não validada.
- BIFI, C. R. et al. **A análise envoltória de dados para seleção de pacientes com
  maior risco cardíaco: uma aplicação na área da saúde**. XII SIMEP, 2024.
  [Registro e artigo](https://dspace.sti.ufcg.edu.br/handle/riufcg/43407).
- SOUSA, R. N.; BRITO, R. X. **Técnicas de Inteligência Computacional Como
  Mecanismo Auxiliador na Triagem da Possibilidade de Ataque Cardíaco em Adultos**.
  ENUCOMPI, 2021. [DOI: 10.5753/enucompi.2021.17758](https://doi.org/10.5753/enucompi.2021.17758).

As variáveis e a validação foram adaptadas à base Kaggle deste projeto; os números
dos artigos não são diretamente comparáveis aos resultados aqui obtidos.
