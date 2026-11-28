# SERS-Studio

Simulador de substratos SERS (vidro, polímero, sol-gel) e nanotags, da Phareon. Motores
eletromagnéticos próprios e validados, sobre constantes ópticas medidas, com modelos de
dispositivo calibrados contra os espectros do lote fwraman e as ressalvas do relatório
entrando como incerteza.

## Instalar e abrir

    ./instalar.sh          # sem root; cria ~/.local/bin/sers-studio e a entrada de menu
    sers-studio            # interface (temas claro e escuro, design Phareon)
    sers-studio --validar  # bateria de validação (1–3 min) → docs/validacao.md
    sers-studio --exemplos PASTA   # figuras, células e vídeos de demonstração
    sers-studio --diagnostico

## Telas

| tela | o que faz |
|---|---|
| Materiais | n, k e ε de 30+ materiais com procedência; correção de tamanho; meio efetivo; importar n,k medido |
| Célula | gera células com base física (nucleação + polimento + ataque, RSA, redes, sol-gel, polímero, nanotag, agregados, dímero, nanoestrela); 3-D, corte; exporta JSON, CSV, **STL** (COMSOL), **DDSCAT**; vídeo 360° |
| Solvers | Mie multicamada, dímero exato, DDA da célula, FDFD 2-D do corte, filmes, FDTD; espectro, mapa de campo, EF de superfície; vídeo do campo |
| Dispositivos | rotas A/B/C do mestrado, curva EF × ataque, polímero, sol-gel, nanotag, leitor de poucos canais |
| Tempo | manchamento (1–90 d), tratamento térmico (Ostwald), aquecimento e fotodegradação, cinética de ligação, pulso FDTD; vídeos |
| Espectrômetro | espectro virtual no formato .txt do lote; série diluída virtual para o `raman_serie_diluicao.py` |
| Calibração | reanálise do lote; posterior de φ·EF; previsão da série diluída |
| Estatística | Sobol, Monte Carlo, hot spots (Le Ru), mapas de uniformidade × spot, poder estatístico, ROC do ensaio celular |
| Validação | cada motor contra a referência |

Física, validade e procedência: [docs/fisica.md](docs/fisica.md). Decisões: [docs/decisoes](docs/decisoes).

## Testes

    python -m unittest discover -s tests -t .

## Licença
Apache-2.0. Constantes ópticas: refractiveindex.info (CC0); espectros de corantes:
PhotochemCAD/OMLC e FPbase; padrões NIST SRM 2241/2242a/2244/2246a (coeficientes dos
certificados).
