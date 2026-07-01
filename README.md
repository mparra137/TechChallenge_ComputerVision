# Tech Challenge Fase 1 - Entrega B

Este pacote organiza os artefatos da Fase 1 com foco em apoio a analise inicial de exames medicos em ambiente hospitalar. O estudo utiliza diagnostico de cancer de mama como caso de uso para comparar uma abordagem tabular e uma abordagem por imagem.

## Conteudo da entrega

- Codigo-fonte em `scripts/` e `src/`.
- README com instrucoes de execucao.
- Relatorio tecnico em `docs/relatorio_fase1.md` e no PDF `Relatorio_Tecnico_Fase1.pdf`.
- Modelos treinados em `models/`.
- Resultados, metricas e figuras em `reports/`.
- Features extraidas para a etapa de imagem em `features/`.
- Metadados e referencias de dataset em `data/`.

## Estrutura principal

- `scripts/`: pipelines executaveis.
- `src/`: utilitarios de dados e modelagem.
- `data/`: metadados, amostras e links de download.
- `features/`: features extraidas para a etapa de classificacao por imagem.
- `models/`: modelos treinados e relatorios associados.
- `reports/`: metricas, matrizes de confusao, curvas ROC e Grad-CAM.
- `docs/`: relatorio tecnico da entrega.

## Requisitos

- Python 3.10 ou superior.
- Ambiente virtual ativo.

Instalacao:

```bash
pip install -r requirements.txt
pip install -r requirements-image.txt
```

## Como executar

### 1. Pipeline tabular

```bash
python scripts/run_tabular_pipeline.py
```

### 2. Extracao de features das imagens

```bash
python scripts/extract_features.py --project-dir . --img-dir data/cbis_ddsm_demo --uid-csv data/uid_label_map.csv --out-dir features --img-size 128 --batch-size 32 --num-workers 4
```

### 3. Treino do classificador sobre features

```bash
python scripts/train_classifier.py --project-dir . --features-dir features --out-dir models --n-estimators 200
```

### 4. Treino CNN em PyTorch

```bash
python scripts/train_cnn_pytorch.py
```

### 5. Grad-CAM

```bash
python scripts/generate_gradcam.py --project-dir . --data-dir data/cbis_ddsm_images_v2/val --model-path models/cnn_resnet50_cpu.pth --out-dir reports/gradcam --max-images 8
```

## Datasets

O dataset tabular usa `load_breast_cancer` do `scikit-learn`, sem download manual. Para a etapa de imagem, este pacote inclui apenas metadados e referencias de download para manter a entrega compacta.

## Resultados resumidos

- Regressao Logistica: acuracia de 97.37% e ROC-AUC de 0.9974.
- Random Forest: acuracia de 96.49% e ROC-AUC de 0.9953.
- CNN ResNet: resultados salvos em `reports/cnn_classification_report.json` e `reports/cnn_metrics_summary.json`.

## Observacao

Os dados brutos completos de imagem nao foram duplicados neste pacote por volume. Os links oficiais e os metadados necessarios para reconstituicao estao incluidos.