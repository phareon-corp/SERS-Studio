# SERS-Studio

Simulador de substratos SERS (vidro, polímero, sol-gel) e nanotags, da Phareon. Motores
eletromagnéticos próprios e validados, sobre constantes ópticas medidas, com modelos de
dispositivo que podem ser calibrados contra espectros Raman medidos, com as ressalvas da
análise entrando como incerteza.

## Instalar e abrir

    ./instalar.sh          # sem root; cria ~/.local/bin/sers-studio e a entrada de menu
    sers-studio            # interface (temas claro e escuro, design Phareon)
    sers-studio --validar  # bateria de validação (~40 s) → docs/validacao.md
    sers-studio --exemplos PASTA   # figuras, células e vídeos de demonstração
    sers-studio --diagnostico

## Telas

| tela | o que faz |
|---|---|
| Materiais | n, k e ε de 30+ materiais com procedência; correção de tamanho; meio efetivo; importar n,k medido |
| Célula | gera células com base física (nucleação + polimento + ataque, RSA, redes, sol-gel, polímero, nanotag, agregados, dímero, nanoestrela); 3-D, corte; exporta JSON, CSV, **STL** (COMSOL), **DDSCAT**; vídeo 360° |
| Solvers | Mie multicamada, dímero exato, DDA da célula, FDFD 2-D do corte, filmes, FDTD; espectro, mapa de campo, EF de superfície; vídeo do campo |
| Dispositivos | rotas de fabricação A/B/C (metal nucleado no vidro e encapsulado, exposto por ataque químico, ou coloide ancorado na superfície), curva EF × ataque, polímero, sol-gel, nanotag, leitor de poucos canais |
| Tempo | manchamento (1–90 d), tratamento térmico (Ostwald), aquecimento e fotodegradação, cinética de ligação, pulso FDTD; vídeos |
| Espectrômetro | espectro virtual em .txt de duas colunas; série diluída virtual, para testar a detecção |
| **Analisador** | lote (pasta/.zip/arquivos; txt, csv, JCAMP-DX) → QC → pré-processamento etapa por etapa → descritores, ajustes de bandas com incerteza, detecção do analito, estatística entre grupos → relatório PDF/HTML/CSV e projeto `.sersproj` reproduzível; cada número com ficha e selo de procedência ([docs/analisador.md](docs/analisador.md)) |
| Calibração | reanálise do lote; posterior de φ·EF; previsão da série diluída |
| Estatística | Sobol, Monte Carlo, hot spots (Le Ru), mapas de uniformidade × spot, poder estatístico, ROC do ensaio celular |
| Validação | cada motor contra a referência |

## Analisar um lote em 5 passos

1. Abra a tela **Analisador** e escolha a **receita** (`vidro_TGZ_R6G` exige os dados medidos
   opcionais, abaixo; `sers_reporter` e `carbono_amorfo` são pontos de partida).
2. **pasta… / .zip… / arquivos…** para abrir o lote. Confira na aba *lote* como cada nome foi
   lido pelo **molde** (vermelho = não casou) e preencha a **ficha do lote** (laser, potência…).
3. **analisar o lote**. Veja o *QC* (semáforo, discrepantes) e, em *pré-processamento*, mexa
   nas etapas de cada ramo com a prévia antes/depois/resíduo; **aplicar ao lote** reanalisa.
4. Leia *descritores*, *ajustes* (± erro, AIC/BIC, N±1), *detecção* e *estatística* (Welch com
   Bonferroni/Holm/BH, g de Hedges, réplicas para 80 % de poder). Clique num ponto de qualquer
   gráfico para abrir o espectro, o ajuste e o resíduo daquela medida.
5. **salvar projeto…** (`.sersproj`: método, versões, SHA-256 das entradas e CSVs) e
   **exportar relatório…** (PDF, HTML, CSV). Reabrir e reanalisar dá os mesmos CSVs.

Física, validade e procedência: [docs/fisica.md](docs/fisica.md). Decisões: [docs/decisoes](docs/decisoes). Analisador: [docs/analisador.md](docs/analisador.md).

## Dados medidos opcionais

Algumas funções usam um conjunto de espectros medidos e os números de referência da análise
deles, que **não são distribuídos** com o programa. Sem eles, o programa funciona normalmente:
abra qualquer lote no Analisador. Quando disponíveis, são lidos da pasta indicada em
`SERS_STUDIO_DADOS` (padrão: `~/Documentos/Phareon/Pesquisa-SERS/dados/`), com esta estrutura:

    fwraman/          (ou fwraman.zip) — espectros .txt de duas colunas
    medidas/          números de referência (raman_numbers.json, ...)

Com esses dados, a receita `vidro_TGZ_R6G` e a matriz "Vidro TGZ" usam os valores medidos (sem
eles, um molde ilustrativo), e os testes de aceitação e a validação incluem os casos
correspondentes.

## Referências internas

Na documentação e nas tabelas de validação, valores marcados como *relatório* ou *dossiê* vêm
de documentos internos não publicados. Os demais citam a fonte original
(veja [docs/fisica.md](docs/fisica.md)).

## Testes

    python -m unittest discover -s tests -t .

Sem os dados medidos anexados, os testes que dependem do lote são pulados (aparecem como *skipped*).

## Licença
Apache-2.0. Constantes ópticas: refractiveindex.info (CC0); espectros de corantes:
PhotochemCAD/OMLC e FPbase; padrões NIST SRM 2241/2242a/2244/2246a (coeficientes dos
certificados).
