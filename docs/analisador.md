# Analisador Raman

Tela **Analisador** (entre *Espectrômetro* e *Calibração*) e núcleo `sers_studio/analise/`
(sem Qt, testável). Arquitetura e decisões: [ADR-002](decisoes/ADR-002-analisador-raman.md).

Todo número da tela tem **ficha** (o que é, efeito, faixa, fonte) no botão **?** e um
**selo de procedência**:

| selo | procedência | quando |
|---|---|---|
| **M** | medido | vem deste lote ou de um certificado de calibração |
| **L** | literatura | valor publicado (artigo, norma, banco de dados) |
| **E** | estimado | inferido indiretamente ou assumido por falta de dado — confirmar |
| **A** | ajustado | saiu de um ajuste a dados medidos (tem erro do ajuste) |
| **P** | padrão do programa | escolha razoável do programa, não é medida |
| **S** | esquemático | só ilustrativo |

Cada aba tem o painel **Como foi calculado** (equação, passos, hipóteses, onde quebra,
referências).

---

## 1. Importação

**Formatos.** Texto de duas colunas (`.txt .csv .dat .tsv`) com separador tab, vírgula, ponto e
vírgula ou espaço; vírgula decimal é detectada (`100,5;10,25`). Linhas de cabeçalho são
guardadas e ignoradas. CSV multicoluna: 1ª coluna = eixo, demais = espectros (nomes do
cabeçalho). JCAMP-DX: `##XYDATA=(X++(Y..Y))` em AFFN ou ASDF comprimido (SQZ/DIF/DUP, com a
verificação de Y) e `##XYPOINTS=(XY..XY)`. Opcionais: Renishaw `.wdf` (instale
`renishawWiRE` no venv) e Princeton `.spe` (leitor próprio, SPE 2.x com eixo pelo polinômio do
cabeçalho; SPE 3.0 sai em pixels — **não testado com arquivo real**). Eixo fora de ordem é
ordenado.

**Fontes.** Pasta, `.zip` ou lista de arquivos. Cada espectro guarda origem e SHA-256.

### Como escrever um molde de nome

O molde transforma o nome do arquivo (sem extensão) em metadados. O que não for campo é texto
literal.

| sintaxe | casa com | valor |
|---|---|---|
| `{campo}` | texto sem `-` nem `_` | texto |
| `{campo:alfa}` | só letras | texto |
| `{campo:int}` / `{campo:float}` | número | int / float |
| `{campo:texto}` | qualquer coisa (curto) | texto |
| `{campo:conc}` | `1e-6`, `10u`, `100n`, `1m` | número em mol/L (use `M` logo depois) |
| `{campo:flag=TEXTO}` | o TEXTO exato | verdadeiro se aparece |
| `[ ... ]` | trecho opcional | campos ausentes = `None` (flag = falso) |

Lote fwraman (vem pronto na receita `vidro_TGZ_R6G`):

    {vidro:alfa}-{ag:int}AG[-{tratamento:flag=12h}][-{rodamina:flag=Rod}][-{conc_M:conc}M]_{replica:int}

`TGZ-10AG-12h-Rod-1e-6M_3` → vidro TGZ, ag 10, tratamento sim, rodamina sim, conc 1×10⁻⁶ M,
réplica 3. A aba **lote** mostra ao vivo como cada nome foi lido; os que não casam ficam em
vermelho. Dica: prefira `flag=` a `{campo}` para trechos opcionais vizinhos — `[-{a}][-{b}]`
é ambíguo (o primeiro opcional engole o que for do segundo).

**Ficha do lote.** Laser, potência, objetiva/NA, tempo, acumulações, grade, analito,
concentração, solvente, data. Campo que a receita preenche sem medida fica **E** com a nota
de como foi inferido (ex.: *laser 532 nm inferido da emissão da R6G; confirmar*). Editar o
campo na tela o torna **M** ("informado na ficha do lote").

## 2. Controle de qualidade

| grandeza | definição | onde quebra |
|---|---|---|
| offset | mediana de y para x < −15 cm⁻¹ | eixo que começa depois do limite: usa o percentil 1 |
| ruído de escuro | DP de y − offset na mesma região | — |
| linha do laser | gaussiana + constante em −30…40 cm⁻¹; FWHM = 2,3548·σ | — |
| saturação | pontos ≥ limite, ou platô ≥ 3 pontos no máximo (limite = 0) | detector que satura sem platô |
| raios cósmicos | pico de 1 pixel > 10 σ_local, σ = 1,4826·mediana\|Δ²y\|/√6 em 31 pontos; janela do laser ignorada | raios de 2+ pixels |
| SNR | altura sobre a reta das bordas da janela ÷ σ (segundas diferenças) | bandas sobrepostas: "altura" depende da janela |
| passo do eixo | x[1]−x[0] e x[−1]−x[−2] | — |

Semáforo: **falha** = saturado; **aviso** = raio cósmico, SNR baixa ou offset fora do lote.
Discrepantes vêm das regras da receita (ex.: `lum_rel > 5` nos espectros sem corante).

**Calibração.** Eixo por padrão de deslocamento (Si 520,7; poliestireno e ciclo-hexano pelos
valores da ASTM E1840 tabulados em McCreery 2000 — confirmar no padrão): ajuste lorentziano
de cada banda achada e polinômio medido→referência (grau 0, 1 ou 2 conforme o nº de bandas).
Intensidade pelos certificados NIST SRM 2241/2242a/2244/2246a. Sem padrão no lote, isso vira
ressalva registrada no projeto. (No lote fwraman não há padrão.)

## 3. Pré-processamento (etapas)

Uma receita tem **ramos**: listas nomeadas de etapas. Cada descritor, ajuste ou detecção lê de
um ramo. A aba **pré-processamento** edita um ramo: reordenar (arrastar), ligar/desligar
(caixa), parâmetros (com ficha), vista antes/depois/resíduo com atualização ao mexer
(debounce de 250 ms) e **aplicar ao lote**.

| etapa | equação | hipótese | onde quebra |
|---|---|---|---|
| corte | mantém x_min ≤ x ≤ x_max (padrão 150 cm⁻¹: filtro de borda) | sinal útil começa após o filtro | cortar antes do despike muda o MAD dele |
| offset | y ← y − mediana{y : x < limite} | offset constante no detector | sem região escura |
| despike | r = y − mediana₅(y); troca y_i se r_i > k·1,4826·mediana\|r\| e vizinhos abaixo | raio = 1 pixel | o MAD é **global**: sobre bandas fortes troca ~2–9 pontos de ruído por espectro (efeito < 2 % na altura local); mantido para reproduzir o relatório |
| Savitzky-Golay | polinômio de grau p em 2m+1 pontos | passo ~uniforme | janela > FWHM achata a banda |
| linha de base — ALS | min Σwᵢ(yᵢ−zᵢ)² + λΣ(Δ²z)², wᵢ = p acima, 1−p abaixo | fundo varia devagar | λ grande deixa fundo; pequeno come bandas largas |
| — arPLS | ALS com pesos logísticos dos resíduos negativos | ruído ~gaussiano | — |
| — SNIP | recorte iterativo em v = log(log(√(y+1)+1)+1) | bandas < 2m pontos | — |
| — polinômio | grau n nas janelas de ancoragem | janelas sem banda | janela com banda puxa a base |
| — rolling ball | abertura morfológica por uma bola | fundo côncavo na escala da bola | — |
| — mediana em janela | constante = mediana na janela | fundo plano | aproximação grosseira (é a do relatório para o vidro) |
| normalização | ÷ área, ÷ y(banda), ÷ ‖y‖ | padrão interno estável | H750 muda 4–9× com 12 h |
| interpolação | eixo comum x_min:passo:x_max | — | fora do eixo repete a borda |

A linha de base pode ser estimada **só numa região** (`regiao_min`/`regiao_max`); fora dela é
estendida pelo valor da borda.

**Alerta obrigatório.** Se a área da linha de base removida passar de `alerta_pct` % da área
do sinal corrigido, a tela avisa que o "fundo" pode ser luminescência real e oferece **guardar
como descritor** (tipo `area_linha_base`). No fwraman, o fundo das amostras de 12 h é
informação física (e no ramo `r6g` a linha de base *é* a fluorescência usada na razão).

## 4. Descritores (sem modelo)

| tipo | definição |
|---|---|
| `altura` | y(posição), interpolação linear |
| `razao_alturas` | y(p₁)/y(p₂) |
| `relativa` | y(posição)/y(referência) |
| `area` | ∫y dx na janela (trapézios) |
| `centroide` | Σx·y/Σy nos pontos da janela aberta (soma direta, como no relatório) |
| `fwhm` | cruzamentos de meia altura do máximo da janela |
| `media` | média de y na janela (nível de luminescência) |
| `centroide_nm` | centroide de max(y,0) convertido por λ = 10⁷/(10⁷/λ_laser − Δν̃) |
| `area_linha_base` | ∫ linha de base removida na janela |
| `razao` | descritor/descritor, com piso opcional `den_min` |

Descritores do vidro TGZ (receita `vidro_TGZ_R6G`): **H445, H665, H750** (alturas no ramo
vidro); **r440_750** = H445/H750 (pontes/terminais); **r750_665** = H750/H665 (proxy
TeO₃/TeO₄); **cent_low** (330–560) e **cent_high** (600–860); **lum** = média do sinal sem
suavizar em 1200–3700; **lum_rel** = lum/max(H750, 1) — o resumo por grupo usa a **mediana**
deste (como o relatório), a **média** dos demais.

## 5. Ajuste de bandas

Formas parametrizadas por altura a, centro c e FWHM w: gauss, lorentz, voigt (+ largura
lorentziana `wl`), pseudo-Voigt (+ fração `eta`), BWF (+ `q`, banda G do carbono).
Restrições: centro ± folga, largura compartilhada, amplitudes ≥ 0, parâmetros fixos
(`fixos: [a, c, w, extra]`), limites no fundo polinomial (`base_lim`).

| saída | significado |
|---|---|
| centro ± erro, FWHM ± erro, altura ± erro | erro = √diag da covariância escalada pela variância residual |
| área, área relativa | gauss a·w·√(π/4ln2); lorentz a·π·w/2; outras por integração |
| R², AIC, BIC | qualidade e comparação de modelos (menor é melhor) |
| erro bootstrap | 200 reamostragens dos resíduos, semente da receita |
| N−1 / N / N+1 | tira a banda de menor área / põe uma no maior resíduo; ΔBIC > 6 = evidência forte |
| correlação | \|ρ\| > 0,95 → aviso de parâmetros não identificáveis |
| "parou no limite" | restrição ativa: o erro reportado não vale |

Moldes em `sers_studio/dados/bandas/*.yaml`: `vidro_TGZ`, `R6G`, `carbono_DG`, `4-MBA`,
`DTNB`, `MGITC`, `4-MPy`. Formato:

```yaml
nome: R6G
forma: lorentz               # padrão das bandas
largura_compartilhada: true
w_comp0: 18.0                # largura compartilhada inicial
w_comp_lim: [8.0, 40.0]
ordem_base: 1                # fundo polinomial
centro_base: 1400            # x₀ do fundo
b0_janela: [880, 1050]       # (opcional) chute do fundo = mediana nesta janela
fator_a0: 1.0                # altura inicial = fator × sinal no centro
filtro_fwhm: 33.747          # (só detecção) FWHM do molde do filtro casado
bandas:
  - {nome: "1363", centro: 1363, folga: 10, w0: 30, w_min: 2, w_max: 300, a0: 1.0,
     rel: 1.0, pos_medida: 1365.358}   # rel/pos_medida: proporção e posição do filtro casado
```

## 6. Detecção do analito

Filtro casado igual ao do relatório: resíduo interpolado na grade 900–2000/0,5; amplitude =
projeção do molde (média removida) onde molde > 2 % do máximo; nulo empírico com o molde
deslocado −180…−27 e 25…178 cm⁻¹ de 3 em 3 (**104 posições**, p mínimo ≈ 0,0095); z e p
empíricos. Fluorescência = linha de base ALS na banda (1363 cm⁻¹); **razão R/F** = 100·A/F.
Ganho = média do grupo / média da referência (a receita exclui o espectro de carbono). A
tela mostra também o ganho contra só a referência com fluorescência > mínimo (~4,2× no
fwraman, não ~10×).

**Série diluída** (porte de `raman_serie_diluicao.py`): nomes com concentração
(`…-Rod-1e-6M_3`, `…-10uM_1`); detecção = p ≤ 0,02; resumo por grupo × concentração; **LOD**
= menor concentração com ≥ 50 % detectados; **inclinação** log-log da amplitude (1 = linear);
**EF analítico** = (I/C)_SERS / (I/C)_ref contra o grupo `00AG` na maior concentração
detectada — sem referência detectada, o EF é marcado como limite inferior.

**Pontes.** *inferir φ·EF* chama `calibracao/inferencia.py` com o ganho na razão;
*gerar série diluída virtual* abre a mesma função da tela Espectrômetro com o laser e o analito
da ficha do lote.

## 7. Estatística

Grupos pelos fatores da receita (sem discrepantes nem excluídos); média, DP, mediana, n.
Contrastes: `{fator, referencia, por}` (cada nível contra a referência, estratificado) ou
`{fator}` sozinho (todos os pares). Welch para cada descritor × contraste; correção sobre a
família inteira: Bonferroni, Holm ou Benjamini-Hochberg (selecionável na tela). Tamanho de
efeito g de Hedges com IC 95 %; réplicas por grupo para 80 % de poder (t não central,
α corrigido). PCA dos descritores padronizados. Grupos com n < 3 geram aviso.

## 8. Receitas

`sers_studio/dados/receitas/*.yaml` — carregáveis, editáveis (botão **YAML…**) e salváveis:

| receita | uso |
|---|---|
| `vidro_TGZ_R6G` | reproduz o relatório do fwraman |
| `sers_reporter` | nanotags com repórter (4-MBA; troque o molde) |
| `carbono_amorfo` | bandas D/G (corante carbonizado) |

Chaves: `nome, versao, descricao, molde_nome, semente, lote` (ficha), `qc` (fichas do QC),
`ramos` ({nome: [etapas]}), `descritores`, `discrepantes`
(`{descritor, maior_que|menor_que, filtro, motivo}`), `excluir` (`{nome, motivo}`),
`estatistica` (`fatores, filtro, descritores, contrastes, correcao, alfa, confianca, poder`),
`ajustes` (`{nome, rotulo, ramo, molde, janela, filtro, excluir_discrepantes, bootstrap, …}`
+ qualquer chave do molde), `deteccao` (`{nome, ramo, molde, grade, mascara, deslocamentos,
banda_fluorescencia, fluor_min, limiar_p, filtro, emissao, ganho}`), `calibracao`
(`{espectro_padrao, padrao, srm_intensidade}`), `exportar_vidro`, `ressalvas`, `notas`.
Filtros são `{campo_do_molde: valor}` (valor pode ser lista).

## 9. Arquivo de projeto `.sersproj`

Pasta (ou `.sersproj.zip`) com:

- `projeto.yaml` — `formato: sersproj/1`, data, versões (programa, Python, NumPy, SciPy,
  Matplotlib), semente, `fonte`, `arquivos` (origem + SHA-256 de cada entrada),
  `receita_hash`, `receita` (como usada), `receita_original` (como carregada — para o diff),
  `ficha_lote` (valor + procedência + nota), `resultados` (lista de CSVs) e `resumo`.
- CSVs: `descritores_por_espectro`, `resumo_por_grupo`, `ajustes`, `testes`, `qc`,
  `deteccao`, `ganhos`, `parametros_vidro` (+ `serie_*` se houver série diluída).

Reabrir confere os SHA-256; **reanalisar dá CSVs idênticos byte a byte** (formatação fixa,
10 algarismos significativos, ordem estável). A aba *ressalvas e projeto* mostra o **diff**
dos parâmetros que mudaram em relação à receita carregada (ex.: `ramos.r6g[2].lam: 3000 →
10000`).

## 10. `parametros_vidro.csv`

Uma linha por espectro de vidro deconvoluído (receita: `exportar_vidro: vidro_deconv`):

| coluna | conteúdo |
|---|---|
| `espectro` | nome do arquivo |
| campos do molde | `vidro, ag, tratamento, rodamina, conc_M, replica` |
| `r2` | R² da deconvolução |
| `area_rel_<banda>` | área da banda / soma das áreas (soma = 1) — **é isto que calibra o modelo de vidro por composição (etapa futura)** |
| `centro_<banda>`, `fwhm_<banda>` | posição e largura ajustadas (cm⁻¹) |

Bandas do molde `vidro_TGZ`: 350, 445, 495, 665, 745, 800. Leia as áreas relativas, não as
alturas/larguras individuais (bandas muito sobrepostas, \|ρ\| alto); a banda de ~350 costuma
parar no limite inferior (320 cm⁻¹).

## 11. Relatório

**exportar relatório** grava `relatorio.pdf` (PdfPages, sem dependência nova),
`relatorio.html` (figuras embutidas) e os CSVs: ficha e ressalvas do lote, QC, método completo
com a procedência de cada parâmetro, descritores por grupo, testes, detecção, ajustes,
discrepantes e figuras.
