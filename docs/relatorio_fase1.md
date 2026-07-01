# Relatorio Tecnico - Tech Challenge Fase 1

## 1. Identificacao do projeto

- Repositorio Git: informar a URL publicada do projeto na submissao.
- Tema: apoio a analise inicial de exames medicos em ambiente hospitalar.
- Caso de uso: classificacao de cancer de mama.
- Codigo-fonte: pastas `scripts/` e `src/`.
- Instrucoes de execucao: `README.md`.
- Modelos e resultados: `models/`, `reports/` e `features/`.
- Enunciado de referencia: `Enunciado_Tech_Challenge_B.pdf`.

## 2. Objetivo

O objetivo desta entrega foi construir uma base funcional para apoio ao diagnostico por meio de duas frentes complementares:

- classificacao tabular com atributos clinicos e morfologicos;
- classificacao de imagens de mamografia com rede convolucional.

Essa organizacao atende ao desafio de processar resultados de exames automaticamente e destacar informacoes relevantes para analise inicial.

## 3. Bases de dados

### 3.1 Base tabular

O pipeline tabular usa o dataset Breast Cancer Wisconsin carregado por `load_breast_cancer` do `scikit-learn`. A base possui 569 amostras, 30 atributos numericos e alvo binario.

### 3.2 Base de imagens

Para visao computacional foi utilizado o CBIS-DDSM, com metadados e organizacao local para treino, validacao e teste. Neste pacote foram mantidos os metadados e amostras leves necessarios para documentacao e reproducao da estrutura.

## 4. Analise exploratoria

### 4.1 Frente tabular

Os dados tabulares apresentam boa separacao entre classes em medidas ligadas a area, perimetro, concavidade e pontos concavos. A leitura de importancia de variaveis do Random Forest confirmou esse comportamento, com destaque para `worst area`, `worst concave points`, `mean concave points` e `worst radius`.

### 4.2 Frente de imagem

Na etapa de mamografias, o desempenho mostrou dependencia maior de configuracao de treino, particionamento e volume util de dados. O historico salvo em `reports/cnn_history_pytorch.json` registra melhora no treino e instabilidade relativa na validacao.

## 5. Pre-processamento

### 5.1 Tabular

- separacao entre atributos e alvo;
- padronizacao com `StandardScaler`;
- divisao treino/teste com `train_test_split` e `random_state=42`.

### 5.2 Imagens

- redimensionamento para 128x128;
- normalizacao com estatisticas do ImageNet;
- augmentation simples com `RandomHorizontalFlip`;
- organizacao em pastas por classe para uso com `ImageFolder`.

## 6. Modelos utilizados

### 6.1 Regressao Logistica

Usada como baseline pelo equilibrio entre simplicidade, interpretabilidade e desempenho em classificacao binaria.

### 6.2 Random Forest

Adotado por sua capacidade de capturar relacoes nao lineares e fornecer importancia de variaveis.

### 6.3 ResNet com transfer learning

Na etapa de imagem foi utilizada uma arquitetura ResNet com ajuste da camada final para classificacao binaria, aproveitando pesos pre-treinados e reduzindo custo de treinamento.

## 7. Resultados

### 7.1 Resultados tabulares

Com base em `reports/tabular_summary.json`:

- Regressao Logistica: acuracia de 97.37% e ROC-AUC de 0.9974.
- Random Forest: acuracia de 96.49% e ROC-AUC de 0.9953.

### 7.2 Resultados da CNN

Os resultados da etapa de imagem estao documentados em `reports/cnn_classification_report.json`, `reports/cnn_metrics_summary.json` e `reports/cnn_history_pytorch.json`.

Com base nesses artefatos, os principais numeros da CNN foram:

- modelo: ResNet50 com transfer learning;
- melhor epoca por `val_loss`: 6;
- `val_loss` minimo: 0.6325;
- amostras de validacao: 250;
- acuracia: 64.8%;
- ROC-AUC: 0.7469.

Na leitura por classe:

- benign: precisao de 75.96%, recall de 55.63% e F1-score de 64.23%;
- malignant: precisao de 56.85%, recall de 76.85% e F1-score de 65.35%.

Interpretacao:

- o pipeline permaneceu funcional de ponta a ponta e conseguiu separar parcialmente as classes nas imagens;
- o recall mais alto para `malignant` e um ponto positivo para triagem inicial, porque reduz o risco de nao sinalizar casos suspeitos;
- por outro lado, a precisao mais baixa nessa classe indica ocorrencia relevante de falsos positivos, o que ainda limita uso mais confiavel;
- o desempenho geral mostra que a frente de imagem e viavel como base tecnica, mas ainda requer evolucao em generalizacao antes de qualquer uso mais robusto.

## 8. Interpretacao

A interpretacao do modelo tabular foi apoiada por importancia de atributos. Na frente de imagem, a analise visual por Grad-CAM foi registrada em `reports/gradcam/`.

## 9. Analise critica

Os resultados tabulares mostram desempenho muito forte em ambiente estruturado. Na frente de imagem, a entrega comprova viabilidade tecnica do pipeline para analise inicial de exames, mas ainda exige refinamento antes de qualquer aplicacao mais robusta.

O projeto deve ser entendido como ferramenta de apoio. A avaliacao final permanece sob responsabilidade do profissional de saude.

## 10. Conclusao

Esta entrega apresenta codigo organizado, instrucoes de execucao, modelos treinados, evidencias quantitativas e relatorio tecnico consistente com os objetivos da Fase 1. A frente tabular ficou madura como baseline e a frente de imagem ficou operacional com base solida para evolucao.