# Física, validade e procedência — SERS-Studio

Cada motor, o que resolve, onde vale e contra o que foi validado. Os números de validação
atualizados ficam em [validacao.md](validacao.md) (`sers-studio --validar`).

## Materiais (`fisica/materiais.py`)

Índice complexo m = n + ik, convenção exp(−iωt). Constantes medidas do banco público
refractiveindex.info (CC0), com o arquivo original em `sers_studio/dados/nk/` e a referência
no cabeçalho de cada um:

| material | fonte | observação |
|---|---|---|
| Au, Ag, Cu | Johnson & Christy, PRB 6, 4370 (1972) | também McPeak 2015 (Au, Ag) |
| Al | Rakić 1995 | |
| SiO₂ | Malitson 1965 | |
| N-BK7 | Schott | |
| soda-cal | Rubin 1985 | lâmina de microscopia |
| GeO₂ | Fleming | |
| TiO₂, ZnO, Si₃N₄, ZrO₂, Ta₂O₅ | Sarkar, Bond, Luke, Synowicki, Gao | |
| PMMA, PS, PC | Sultanova 2009 | |
| PDMS, PVA | Schneider (Sylgard 184), Schnepf | |
| água, etanol, PBS | Daimon 24 °C, Rheims, Barroso | |
| R6G (filme) | Seckin | |
| **TGZ** | **estimativa**: Cauchy com n_d = 2,00, V_d = 18 | medir e substituir |
| **Ag₂S** | Bennett et al., JOSA 60, 224 (1970) em 300–400 nm; acima, **estimativa** | manchamento |

Correção de tamanho (Kreibig & Vollmer 1995; Coronado & Schatz 2003):
ε(ω,L) = ε_bulk + ωp²/(ω²+iγω) − ωp²/(ω²+iγ(L)ω), γ(L) = γ + A·vF/L_eff, L_eff = 4a/3, A = 1 (0,1–2).

Meios efetivos: Maxwell-Garnett (inclusões diluídas, mantém a ressonância — vidro com
partículas), Bruggeman (simétrico — porosidade de sol-gel), Looyenga.

## Mie (`fisica/mie.py`)

Esferas homogêneas (algoritmo de Bohren & Huffman com derivada logarítmica descendente) e
multicamadas (sistema linear de continuidade por ordem n). Campo próximo vetorial em qualquer
região, inclusive dentro de cascas (o repórter de um nanotag). EF eletromagnético:

    EF(r) = |E(λ_L, r)|² · |E(λ_R, r)|²

Validação: limite de Rayleigh; picos de LSPR do dossiê (Au 20–100 nm, Ag em n = 2,0); EF de
2,2×10³ do dossiê; esfera "invisível" reproduz a onda plana (erro 10⁻¹⁵); continuidade de E
tangencial e D normal nas interfaces; multicamada com camadas iguais = homogênea.

**Não inclui**: substrato e vizinhas.

## Emissor perto de esfera (`fisica/fluorescencia.py`)

Taxas total e radiativa exatas para dipolo ⊥ e ∥ (Kim, Leung & George 1988; Ruppin 1982);
rendimento modificado q = Γr/(Γtot + Γ0(1−q0)/q0); intensificação de fluorescência
F = (|E_r|²q⊥ + |E_t|²q∥)/(|E0|²q0). Sinal conferido: esfera sem perdas dá Γtot = Γrad.

## Dímero exato (`fisica/multiesfera.py`)

T-matriz por superposição para esferas no eixo z. As translações são obtidas por projeção
numérica do campo emitido sobre a superfície da outra esfera (Gauss-Legendre); na geometria
coaxial cada ordem m se desacopla. Amplitudes escalonadas pelo campo na superfície (sem
estouro com n_max ~ 100). Validação: uma esfera = Mie (10⁻¹⁵); dímero sem perdas conserva
energia (C_ext = C_sca a 10⁻⁵); esferas afastadas = 2× Mie; convergência em n_max < 1%.
Gaps de 1 nm em Au 60 nm: EF ~10¹⁰ (dímero de Le Ru & Etchegoin: 1,9×10¹⁰).

## DDA (`fisica/dda.py`)

Dipolos em rede cúbica, polarizabilidade LDR (Draine & Goodman 1993), G·P por FFT, GMRES.
Substrato por dipolos-imagem quase-estáticos + reflexão de Fresnel exata do incidente.
Em metais o erro é ~linear em d (Au r = 20 nm em 600 nm: 64% com d = 2 nm, 34% com
d = 1 nm); a extrapolação de Richardson (d e 2d) dá 2,6%. Campo confiável a mais de ~1,5 d
da superfície. Para gaps estreitos entre esferas, use o dímero exato.

## FDFD 2-D (`fisica/fdfd2d.py`)

Helmholtz em TE e TM na malha de Yee, periódico (Floquet) em x, PML por coordenadas
esticadas, fonte de lâmina com normalização por uma segunda solução homogênea. Validação:
Fresnel (0,2%), filme de TiO₂ contra a matriz de transferência, cilindro de Au contra Mie
de cilindro (TE 0,3%; TM 10% em dx = 1 nm e 4,5% em 0,5 nm). **2-D = fios**: os campos de
esferas são menores que os de fios do mesmo raio.

## FDTD 2-D (`fisica/fdtd2d.py`)

Yee TM com metal Drude + 2 Lorentz ajustado às constantes medidas na banda do pulso
(erro RMS 0,5% em Ag, 2,5% em Au, 400–1000 nm), equação diferencial auxiliar, absorção
graduada em z. Espectro por FFT normalizado por uma corrida vazia. Validação: cilindro de Ag
r = 20 nm, pico do campo próximo em 342,6 nm contra 342 nm do Mie de cilindro.

## Matriz de transferência (`fisica/tmm.py`)

Formalismo de Byrnes; R, T, A em s/p e perfil |E(z)|² (pol. s). Intensificação por
interferência em filmes (sol-gel, polímero).

## Ressonância e Raman (`fisica/raman.py`)

Perfil de excitação pela teoria de transformada (Tonks & Page 1979) a partir da absorção
medida (PhotochemCAD): R6G dá σ(532)/σ(785) ≈ 2,7×10⁴. Seções de choque absolutas são
ordem de grandeza (biblioteca) e entram com faixa.

## Dinâmica (`fisica/dinamica.py`)

- Crescimento de Ostwald (LSW): ⟨r⟩³ − r₀³ = K t; **K não medido** — ajustar ao UV-Vis.
- Manchamento da prata: lei de potência ajustada a Bennett et al., J. Appl. Phys. 40, 3351
  (1969): 0,1 nm em 1 h, 0,3–0,6 nm em 1 dia, 1,5–3 nm em 1 semana, ≥ 6 nm em 1 mês.
- Aquecimento: ΔT = σ_abs I/(4πκR) e disco quente coletivo (Govorov & Richardson 2007).
- Fotodegradação de 1ª ordem; carbonização por Arrhenius (parâmetros a calibrar).

## Instrumento (`espectros/instrumento.py`)

Orçamento de fótons, SNR, LOD (IUPAC, k = 3), dano. Correção de resposta pelos padrões
NIST de intensidade relativa — coeficientes copiados dos certificados (em `dados/nist/`):
SRM 2241 (785 nm), 2242a (532 nm), 2246a (830 nm), 2244 (1064 nm). Eixo e offset (766
contagens) copiados do lote fwraman.

## Modelos de dispositivo (`dispositivos/`)

- **Rota A/B**: estereologia de esferas lognormais no volume + campo calculado; partículas
  cortadas, expostas pelo ataque (soltam com < 50% ancorado) e enterradas (área efetiva de
  intensificação na superfície). UV-Vis previsto do cupom.
- **Rota C**: RSA (Feder 1980), dímero exato com o vizinho mais próximo, média de polarização.
- **Polímero / sol-gel**: profundidade das partículas, penetração do analito, interferência
  do filme, acessibilidade por percolação.
- **Nanotag**: EF dentro da camada do repórter, dispersão de brilho do lote, dímeros.
- **Leitor**: matriz de canais, κ(A), propagação de ruído.

## Calibração (`calibracao/`)

Reanálise do lote com os passos do relatório (reproduz 4892 contagens e 8,0–8,4%). Modelo de
multicamada (generaliza a seção 5.1 do relatório) com EF(d) e F(d) calculados, inferência
por amostragem por importância. O que os dados fixam é **φ·EF** (fração de metal acessível
× EF por molécula), não os dois separados.
