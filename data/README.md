# Dados incluidos neste pacote

Para manter a entrega compacta, este pacote nao replica os conjuntos brutos completos de imagem, que ocupam varios gigabytes.

## Incluido aqui

- `uid_label_map.csv`
- pasta `csv/` com metadados auxiliares
- metadados `metadata_train.csv`, `metadata_val.csv`, `metadata_test.csv` e `metadata_all.csv`
- amostra tabular em `reports/dataset_sample.csv`

## Fontes de download

- Breast Cancer Wisconsin: carregado diretamente por `scikit-learn`
- CBIS-DDSM: https://www.cancerimagingarchive.net/collection/cbis-ddsm/

Os scripts da pasta `scripts/` documentam como preparar e organizar os dados quando o conjunto completo estiver disponivel localmente.