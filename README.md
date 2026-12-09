# MIMO Massivo de Única Célula (Downlink TDD)

Simulação e análise de desempenho do *downlink* de um sistema MIMO Massivo de única célula em operação TDD, desenvolvido para a disciplina **PPGEE3622 — Comunicações Móveis** (PPGEE/UnB).

O simulador avalia os precodificadores lineares **MR (*Maximum Ratio*)** e **ZF (*Zero-Forcing*)** sob estimação MMSE com pilotos ortogonais, perda de percurso pelo modelo *close-in* (CI) e sombreamento log-normal, comparando o **limitante inferior por endurecimento do canal** (forma fechada) com a **taxa ergódica *genie-aided*** (Monte Carlo).

## Estrutura do repositório

```text
.
├── Codigos/
│   ├── canal_mimo.py               # Geometria anelar, modelo CI, sombreamento e estimação MMSE
│   ├── precodificadores.py         # Precodificadores MR e ZF, SINR fechada e taxa genie-aided
│   ├── simulacao_mimo_massivo.py   # Validação e análises principais (M, K, tau_c, SNR na borda e P_u)
│   └── analise_extra_maxmin.py     # Análise complementar: controle de potência Max-Min vs. Uniforme
├── Apresentacao_MIMO_Massivo_Projeto3_Samuel.pdf
└── relatorio_projeto3.pdf
```

## Análises implementadas

1. **Validação geométrica e calibração:** posicionamento uniforme na área do anel ($R = 500\text{ m}$, $r_{\min} = 35\text{ m}$) e calibração no cenário de referência ($\beta_k = 1$, $K = 10$, $\rho_u = 0\text{ dB}$, $\rho_d = 10\text{ dB}$).
2. **Número de antenas ($M \in \{16, 32, 64, 100, 128, 256\}$):** ganho de arranjo, convergência do limitante por endurecimento ($R^{\mathrm{LB}}/R^{\mathrm{erg}}$) e CDF da taxa por usuário.
3. **Carga de usuários ($K \in [2, 50]$) e coerência ($\tau_c \in [50, 1000]$):** compromisso entre multiplexação espacial, graus de liberdade ($M - K$) e custo de pilotos ($\tau_p / \tau_c$).
4. **SNR na borda ($\rho_d \beta_{\mathrm{borda}} \in [-10, 30]\text{ dB}$) e potência de pilotos ($P_u \in [0, 23]\text{ dBm}$):** regimes de ruído vs. interferência e impacto da qualidade da estimação ($\gamma_k/\beta_k$).
5. **Controle de potência Max-Min vs. Uniforme:** comparação entre equidade na célula (taxa do pior usuário) e eficiência espectral agregada.

## Requisitos e execução

Dependências: Python 3 com `numpy` e `matplotlib`.

```bash
pip install numpy matplotlib
```

Para executar as simulações principais e gerar as figuras (salvas automaticamente em `Resultados_Projeto3/`):

```bash
python Codigos/simulacao_mimo_massivo.py
```

Para executar a análise complementar de controle de potência Max-Min vs. Uniforme:

```bash
python Codigos/analise_extra_maxmin.py
```

## Documentação

- **Relatório completo:** `relatorio_projeto3.pdf`
- **Slides da apresentação:** `Apresentacao_MIMO_Massivo_Projeto3_Samuel.pdf`
