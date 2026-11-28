# ADR-002 — Analisador Raman e fundação de clareza

- **Data:** 2026-11-28
- **Status:** aceito
- **Pacote:** 1 (docs/pacotes/PACOTE-01_Analisador-Raman_prompt-claude-code.md)

## Contexto
A análise de espectros estava amarrada a um caso (lote fwraman, R6G, janela 1120–1720 cm⁻¹,
nomes `TGZ-10AG-12h-Rod_1`), e os números da interface apareciam sem dizer o que eram nem de
onde vinham. O pacote 1 pede (a) uma fundação reutilizável de clareza — ficha de parâmetro,
selo de procedência, painel "como foi calculado", arquivo de projeto — e (b) um Analisador
Raman genérico, reproduzível e testável, que reproduza o relatório `Analise_Raman_TGZ`.

O script que gerou o relatório (`raman_analysis.py`, no workspace do Claude Science) foi
encontrado e lido. Ele revela que o relatório **não usa um pré-processamento só**, e sim
quatro cadeias:

| uso | cadeia |
|---|---|
| descritores do vidro | offset (x < −15) → despike (10·MAD) → Savitzky-Golay (9, 2) → linha de base constante = mediana em 880–1050 |
| luminescência | offset → despike (sem suavizar) |
| R6G (filtro casado, razão R/F) | offset → despike → ALS (λ = 3·10³, p = 0,02) só em 850–2100 |
| carbono D/G | offset → despike → ALS (λ = 10⁶, p = 0,01) em 850–2100 |
| deconvolução do vidro | offset → despike (sem suavizar), 6 gaussianas + reta em 240–1050 |

E o resumo por grupo usa **média** para H750, razões e centroides, mas **mediana** para `lum_rel`.

## Decisão

### Camadas
```
sers_studio/nucleo/parametros.py   Parametro (ficha) + Procedencia  — sem Qt
sers_studio/analise/               núcleo do Analisador — sem Qt, testável por unittest
    importacao.py   leitores (txt/csv/multicoluna/JCAMP-DX/wdf/spe), fontes (pasta/zip/lista),
                    molde de nome, ficha de metadados do lote
    qc.py           controle de qualidade por espectro e por lote; calibração por padrão
    etapas.py       etapas serializáveis do pipeline (aplicar/explicar/diagnóstico)
    descritores.py  descritores sem modelo definidos por receita
    ajuste.py       ajuste de bandas (Gauss/Lorentz/Voigt/pseudo-Voigt/BWF) com restrições
    deteccao.py     filtro casado + nulo empírico, razão R/F, série diluída
    estatistica.py  grupos, contrastes, Welch + correções, Hedges g, PCA, poder
    receitas.py     carga/validação/gravação de receitas YAML
    analisador.py   orquestrador: receita + lote → Resultado (tabelas e diagnósticos)
    relatorio.py    CSVs, PDF (PdfPages) e HTML
    projeto.py      .sersproj (pasta ou zip), reanálise idêntica, diff de parâmetros
sers_studio/ui/comum.py            P herda Parametro; Selo, BotaoAjuda, PainelMetodo
sers_studio/ui/tela_analisador.py  a tela, entre "Espectrômetro" e "Calibração"
sers_studio/dados/receitas/*.yaml  vidro_TGZ_R6G, sers_reporter, carbono_amorfo
sers_studio/dados/bandas/*.yaml    moldes de bandas editáveis
```

### Receita com ramos de pipeline
Uma receita tem `ramos`: cada ramo é uma lista nomeada de etapas (`vidro`, `bruto`, `r6g`…).
Descritores, ajustes e detecções dizem de qual ramo leem. Isso permite reproduzir o relatório
sem "casos especiais" no código e deixa explícito, na interface e no relatório, que cada
número tem a sua cadeia. A tela mostra um ramo por vez no editor de pipeline.

### Ficha de parâmetro
`Parametro` (dataclass) leva os campos de `P` mais `significado`, `efeito`, `procedencia`,
`fonte`, `incerteza` (todos opcionais). `P` passa a herdar de `Parametro` sem mudar a ordem
posicional — as telas antigas não mudam. Procedência sem informação vira
`padrao_do_programa`. As etapas do pipeline guardam seus parâmetros como `Parametro`, e a
mesma ficha alimenta o Formulário, o painel "?", a tabela de método do relatório e o YAML.

### Selo de procedência
Seis valores: medido · literatura · estimado · ajustado · padrão do programa · esquemático.
Cores novas nos tokens (`prov-*`, tema claro e escuro) e letra no selo, para não depender só
de cor.

### Reprodutibilidade
`projeto.yaml` guarda a receita completa (após edição), a ficha do lote, versões
(programa, receitas, numpy/scipy), semente, e caminho + SHA-256 de cada arquivo de entrada.
Os CSVs são escritos com formatação fixa (`repr` de float com 10 algarismos significativos,
ordem de linhas e colunas determinística) para que a reanálise dê bytes idênticos. Ao
reabrir, arquivos com hash diferente são apontados antes de reanalisar.

### Dependências
**Nenhuma dependência obrigatória nova.** Sem pandas (o núcleo usa NumPy e `csv`); sem
pyqtgraph (Matplotlib com eventos `pick` bastou para 41 espectros); PDF por
`matplotlib.backends.backend_pdf.PdfPages`. Opcionais, com import protegido e mensagem
amigável: `renishawWiRE` (.wdf) e `spe_loader`/leitor próprio (.spe).

### Padrões de calibração
Si 520,7 cm⁻¹; poliestireno e ciclo-hexano pelos valores da ASTM E1840 como tabulados na
literatura (McCreery, *Raman Spectroscopy for Chemical Analysis*, 2000, tab. 10.1):
poliestireno 620,9 · 795,8 · 1001,4 · 1031,8 · 1155,3 · 1450,5 · 1583,1 · 1602,3 · 2852,4 ·
2904,5 · 3054,3; ciclo-hexano 384,1 · 426,3 · 801,3 · 1028,3 · 1157,6 · 1266,4 · 1444,4 ·
2664,4 · 2852,9 · 2923,8 · 2938,3. **Conferidos contra a tabela secundária, não contra o
documento da ASTM (pago)** — ficam com procedência `literatura` e nota "confirmar no padrão".

## Achados durante a implementação
Registrados em `## Notas de reprodução` no fim deste arquivo à medida que aparecem.

## Consequências
- Telas futuras (banco de materiais, cadeia de processo, microesferas) reaproveitam
  `Parametro`, `Selo`, `PainelMetodo` e `projeto.py`.
- A tela Calibração continua com os seus números (o filtro casado dela usa a janela
  1120–1720 em vez da grade 900–2000 do relatório: 8,38 % vs 8,04 % na razão de Rod_1, dentro
  da tolerância do teste antigo). Ela passa a usar o núcleo novo só para leitura e metadados;
  trocar o filtro mudaria os seus números, e o pacote pede que não mudem.
- O Analisador reproduz o relatório pela receita `vidro_TGZ_R6G.yaml`.

## Alternativas descartadas
- **Um pipeline único por receita:** obrigaria a escolher entre reproduzir o relatório e ser
  genérico.
- **pandas:** facilitaria agrupamentos, mas é ~60 MB a mais no venv e muda comportamento
  entre versões (groupby/observed, dtypes); o volume de dados não justifica.
- **pyqtgraph:** desempenho do Matplotlib bastou (ver medição no teste de desempenho).
- **LaTeX renderizado** no painel de método: Unicode é suficiente e não exige TeX instalado.

## Notas de reprodução
