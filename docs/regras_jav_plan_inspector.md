# Regras do JAV Plan Inspector no fluxo de entrega

O fluxo de `resultado` normaliza as camadas para WGS84 com Z, ordena as linhas
e cria `line_order`. A normalização junta segmentos conectados e não divide
uma linha contínua artificialmente. Partes realmente desconectadas continuam
preservadas para que o Inspector identifique `ROW_SPLIT`, sem inventar uma
ligação entre elas.

Para inspecionar uma entrega existente e criar setores sem zonas vermelhas:

```bash
python scripts/jav_plan_delivery/auto_setorizar.py \
  --linhas-dir executar/testeFinal/ENTRE_RIOS_LINHAS \
  --bordaduras-dir executar/testeFinal/ENTRE_RIOS_BORDADURAS \
  --rotas-dir executar/testeFinal/ENTRE_RIOS_ROTAS_BORDADURA \
  --output-dir executar/testeFinal/ENTRE_RIOS_SETORES
```

Pode-se incluir `--area-restrita caminho/AREA_RESTRITA.shp`. O comando chama o
algoritmo real `jav:inspecionar_talhao` via `qgis_process` e audita divisões de
linhas em grupos contíguos. Ele preserva os originais e grava relatórios em
uma pasta nova. Essa auditoria não cria, por si só, novos polígonos de talhão
nem novas rotas; use os polígonos filhos de `field_partition` para gerar essas
camadas antes da entrega.

## Problemas e tratamento

| Regra do plugin | Tratamento no fluxo |
|---|---|
| `CRS_NOT_WGS84`, `GEOMETRY_WITHOUT_Z` | `normalize_result_shapefiles` reprojeta e amostra Z do MDT. O Inspector final continua sendo a verificação obrigatória. |
| `LINE_ORDER_MISMATCH`, `FEATURE_ORDER_JUMP` | As linhas são ordenadas espacialmente e recebem `line_order` sequencial após a ordenação. |
| `ROW_SPLIT` | A normalização une partes conectadas; partes desconectadas são preservadas para revisão, sem desenhar ligação inventada. |
| Zonas vermelhas de manobra | `auto_setorizar.py` identifica e audita possíveis divisões da sequência de linhas. Para entregar talhões separados, a divisão espacial precisa ocorrer em `field_partition` antes de gerar bordaduras e rotas. |
| `FEATURE_ORDER_JUMP` acima de 50 m | O Inspector compara feições consecutivas com a janela de busca do planner. O fluxo ordena as linhas espacialmente; quando o salto representa blocos distintos, `field_partition` deve gerar polígonos filhos antes da geração das bordaduras/rotas. |
| `ROWS_DISCONNECTED` | A partição espacial mantém `field_id` nos intermediários. Se o Inspector ainda acusar faixas desconectadas no conjunto entregue, a validação interrompe a saída; é preciso dividir os blocos ou acrescentar a linha ausente. |
| `BORDER_INVALID`, `BORDER_MULTIPART`, `BORDER_DUPLICATE` | Não se apaga parte, furo ou cópia automaticamente: a bordadura precisa refletir o limite operacional correto. O Inspector impede a saída setorizada com erro. |
| `ROW_OUTSIDE_BORDER`, `ROW_CROSSES_BORDER` | `partition_lines` recorta as linhas pela geometria do talhão antes de gerar os arquivos finais. |
| `ROW_DUPLICATE` | `partition_lines` elimina linhas coincidentes ou quase coincidentes (até 0,5 m) antes da exportação. |
| `ROW_SPLIT` | Partes que se conectam pelos extremos são unidas. Partes com um vão real permanecem separadas para não desenhar plantio inexistente. |
| `REALIGNMENT_IMPOSSIBLE`, `REALIGNMENT_BORDERLINE` | O Inspector identifica a ponta e a cabeceira; alinhar exige conferir o desenho e o espaço físico disponível. |
| `ROUTE_OUTSIDE_BORDER`, `ROUTE_ON_BORDER`, `ROUTE_SHARP_TURN` | A rota é regenerada como contorno contínuo, recuado e com junções arredondadas. O Inspector final precisa confirmar a folga e o raio em cada geometria. |
| `RESTRICTED_CRS_NOT_UTM`, `RESTRICTED_INVALID` | A área restrita é reprojetada para a zona UTM local e geometrias inválidas são reparadas antes da exportação. |

O Inspector final é a validação autoritativa. Achados vermelhos que exigem
decisões sobre plantio, limites ou obstáculos não devem ser apagados
automaticamente; são apresentados com código e mensagem para correção na
geometria de origem. Itens de “atenção” continuam nos relatórios para revisão
humana.
