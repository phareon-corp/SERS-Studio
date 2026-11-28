# ADR-001 — Motores próprios, validados, em vez de embrulhar um solver externo

- **Data:** 2026-11-28
- **Status:** aceito

## Contexto
O pedido era um simulador "detalhado como o COMSOL" para substratos SERS (vidro, polímero,
sol-gel) e nanotags, calibrado com os espectros medidos. Não há licença de COMSOL/Lumerical
na máquina, e os solvers abertos (MEEP, MNPBEM, DDSCAT) exigem compilação ou MATLAB e não
conversam com as ressalvas do lote.

## Decisão
Escrever os motores em Python/NumPy/SciPy, cada um contra uma solução conhecida:
Mie multicamada; dímero exato por T-matriz com translação por projeção numérica; DDA (LDR +
FFT + GMRES) com extrapolação de Richardson; FDFD 2-D periódico com PML; FDTD 2-D com
Drude-Lorentz ajustado; matriz de transferência. A bateria `sers-studio --validar` é parte do
programa e grava `docs/validacao.md`.

As células unitárias exportam STL, CSV e alvo do DDSCAT para que qualquer resultado possa ser
conferido num solver externo.

## Consequências
- 3-D de onda completa com interface rigorosa não existe aqui: o DDA trata substrato por
  imagem (aproximação) e o FDFD rigoroso é 2-D. Escrito em cada resultado como ressalva.
- DDA em metais é lento para convergir; o programa mostra |m|kd e o erro estimado.
- Tudo roda sem dependência compilada além de NumPy/SciPy/PySide6.

## Alternativas descartadas
- MEEP (FDTD 3-D): exige compilação e não tem materiais medidos com o mesmo rigor sem ajuste.
- Embrulhar o DDSCAT: Fortran, sem campo próximo cômodo e sem o dímero de gap de 1 nm.
