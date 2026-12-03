# Validação dos motores — 2026-12-03

31 de 31 casos dentro da tolerância. Gerado por `sers-studio --validar`.

| motor | caso | calculado | referência | situação |
|---|---|---|---|---|
| Mie | limite de Rayleigh: α de esfera r=10 nm, m=1,5, λ=2000 nm | 3696.1 | 3696 | ok |
| Mie | pico LSPR Au 20 nm em água (dossiê, J&C) | 522.75 | 523 | ok |
| Mie | pico LSPR Au 40 nm em água (dossiê, J&C) | 526.97 | 527 | ok |
| Mie | pico LSPR Au 60 nm em água (dossiê, J&C) | 535.41 | 535 | ok |
| Mie | pico LSPR Au 100 nm em água (dossiê, J&C) | 569.84 | 570 | ok |
| Mie | pico LSPR Ag 40 nm em n=2,0 (dossiê) | 512.9 | 513 | ok |
| Mie | EF a 1 nm no polo, Au 60 nm, 552 nm (dossiê: 2,2e3) | 2287 | 2200 | ok |
| Mie | esfera de índice igual ao meio = onda plana (erro máx.) | 3.3104e-16 | 0 | ok |
| Mie | esfera invisível de 3 µm = onda plana longe (k·r ≫ n_max) | 5.7098e-15 | 0 | ok |
| Mie | nanojato: esfera 3 µm n=1,45 em água, 785 nm, foco z (µm; série BH e miepython: 3,648) | 3.648 | 3.648 | ok |
| Mie | nanojato: idem, |E|² no foco (série BH e miepython: 11,9) | 11.873 | 11.9 | ok |
| Mie | multicamada com camadas iguais = homogênea (Q_ext, 520 nm) | 4.3056 | 4.3056 | ok |
| Emissor | esfera sem perdas: Γ_total = Γ_rad (⊥) | 2.9465 | 2.9465 | ok |
| Dímero | uma esfera só = Mie (erro máx. de campo) | 2.2204e-15 | 0 | ok |
| Dímero | dímero sem perdas: C_ext (teorema óptico) = C_sca (campo distante) | 269.99 | 269.99 | ok |
| Dímero | convergência em n_max: EF no gap 2 nm (50 vs 70) | 3.0441e+09 | 3.0442e+09 | ok |
| Filmes | Fresnel ar/vidro n=1,5 em incidência normal | 0.04 | 0.04 | ok |
| Filmes | antirrefletor λ/4 | 1.2008e-32 | 0 | ok |
| FDFD 2-D | interface ar/vidro (TE): R = 0,04 | 0.040082 | 0.04 | ok |
| FDFD 2-D | cilindro de Au r=20 nm, TE: C_abs vs Mie de cilindro | 11.642 | 11.603 | ok |
| FDFD 2-D | cilindro de Au r=20 nm, TM (plasmon) dx=1 nm | 17.199 | 15.583 | ok — erro de escada; converge com dx |
| DDA | esfera de Au r=20 nm, d=2 nm, 520 nm: C_ext vs Mie | 3571.8 | 3732.3 | ok |
| DDA | Au r=20 nm, 600 nm, Richardson (1 e 2 nm) | 480.58 | 468.51 | ok |
| Estatística | hot spots: % de moléculas com 80% do sinal (Le Ru 2006: 0,64%) | 0.647 | 0.64 | ok |
| Estatística | CV Poisson composto, 100 tags, σ=0,5 (dossiê: 11,3%) | 11.331 | 11.3 | ok |
| Reanálise | razão Raman/fluorescência de 10AG-12h-Rod_1 (relatório: 8,04%) | 8.3752 | 8.04 | ok |
| Reanálise | fluorescência em 1363 de 10AG-12h-Rod_1 (relatório: 4892) | 4892 | 4892 | ok |
| Analisador | offset mediano do detector (relatório: 766,2) | 766.22 | 766.22 | ok |
| Analisador | discrepantes por luminescência = exatamente 00AG-12h_1 e 50AG-12h_3 (erros) | 0 | 0 | ok |
| Analisador | p de Welch H750 12h − 0h | Ag50 (relatório: 5,2e-4; significativo com Bonferroni em 60) | 0.00051875 | 0.00052 | ok |
| Analisador | amplitude R6G do filtro casado, 10AG-12h-Rod_1 (relatório: 393,5) | 393.51 | 393.5 | ok |
