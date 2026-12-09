"""
simulacao_mimo_massivo.py
Simulação do downlink de um sistema MIMO Massivo de única célula em TDD.

Executa:
- Validação da geometria celular (distribuição uniforme na área) e calibração
  do simulador no cenário de referência com beta_k = 1 (MR e ZF);
- Análise 1: variação do número de antenas M (endurecimento e CDF de taxa);
- Análise 2: variação da carga de usuários K e do intervalo de coerência tau_c;
- Análise 3: variação da SNR na borda (rho_d * beta_borda) e potência de pilotos P_u.

Salva as figuras em Resultados_Projeto3/ e as métricas agregadas em JSON.
"""

import json
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from canal_mimo import (
    db_para_linear,
    gerar_canais_mmse_direto,
    gerar_canais_via_observacao,
    gerar_larga_escala,
    linear_para_db,
    perda_percurso_ci_db,
    potencia_ruido_dbm,
    rho_d_por_snr_borda,
    snrs_normalizadas,
    sortear_posicoes_anel,
    sortear_posicoes_raio_uniforme,
    variancia_estimativa_mmse,
)
from precodificadores import (
    controle_potencia_uniforme,
    precodificador_mr,
    precodificador_zf,
    sinr_endurecimento_mr,
    sinr_endurecimento_zf,
    taxa_alcancavel,
    taxa_ergodica_genie,
)


plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


PARAMETROS_BASE = {
    "M": 100,
    "K": 10,
    "tau_c": 200,
    "R": 500.0,
    "r_min": 35.0,
    "fc": 2.0e9,
    "n": 3.0,
    "sigma_sh": 8.0,
    "B": 20.0e6,
    "NF_db": 9.0,
    "Pd_dbm": 40.0,
    "Pu_dbm": 23.0,
    "Nd": 300,
    "Nr": 150,
}


def avaliar_cenario_celular(
    M,
    K,
    tau_c,
    R=500.0,
    r_min=35.0,
    fc=2.0e9,
    n=3.0,
    sigma_sh=8.0,
    rho_d=None,
    rho_u=None,
    Pd_dbm=40.0,
    Pu_dbm=23.0,
    B=20.0e6,
    NF_db=9.0,
    Nd=400,
    Nr=200,
    seed=1234,
    guardar_taxas_usuarios=False,
):
    """
    Executa os dois laços da simulação (Nd sorteios de posições e Nr realizações
    de pequena escala por sorteio) para MR e ZF com controle de potência uniforme.
    """
    if rho_d is None or rho_u is None:
        rho_d_calc, rho_u_calc = snrs_normalizadas(Pd_dbm=Pd_dbm, Pu_dbm=Pu_dbm, B=B, NF_db=NF_db)
        rho_d = rho_d_calc if rho_d is None else rho_d
        rho_u = rho_u_calc if rho_u is None else rho_u

    tau_p = K
    tau_d = tau_c - tau_p
    if tau_d <= 0:
        raise ValueError(f"tau_d deve ser positivo (tau_c={tau_c}, tau_p={tau_p}).")

    rng = np.random.default_rng(seed)
    eta = controle_potencia_uniforme(K)

    soma_lb_mr = np.zeros(Nd)
    soma_lb_zf = np.zeros(Nd)
    soma_erg_mr = np.zeros(Nd)
    soma_erg_zf = np.zeros(Nd)
    qualidade_est = np.zeros((Nd, K))

    taxas_lb_mr_u = np.zeros((Nd, K)) if guardar_taxas_usuarios else None
    taxas_lb_zf_u = np.zeros((Nd, K)) if guardar_taxas_usuarios else None
    taxas_erg_mr_u = np.zeros((Nd, K)) if guardar_taxas_usuarios else None
    taxas_erg_zf_u = np.zeros((Nd, K)) if guardar_taxas_usuarios else None

    for d_idx in range(Nd):
        dist, _, _, _ = sortear_posicoes_anel(K, R=R, r_min=r_min, rng=rng)
        beta, _ = gerar_larga_escala(dist, fc=fc, n=n, sigma_sh=sigma_sh, rng=rng)
        gamma = variancia_estimativa_mmse(beta, tau_p=tau_p, rho_u=rho_u)
        qualidade_est[d_idx] = gamma / beta

        # Taxa alcançável (limitante por endurecimento)
        sinr_mr = sinr_endurecimento_mr(M, rho_d, beta, gamma, eta)
        sinr_zf = sinr_endurecimento_zf(M, K, rho_d, beta, gamma, eta)
        r_lb_mr = taxa_alcancavel(sinr_mr, tau_d, tau_c)
        r_lb_zf = taxa_alcancavel(sinr_zf, tau_d, tau_c)

        soma_lb_mr[d_idx] = np.sum(r_lb_mr)
        soma_lb_zf[d_idx] = np.sum(r_lb_zf)

        # Taxa ergódica (genie-aided) via Monte Carlo sobre Nr realizações
        G_hat, G = gerar_canais_mmse_direto(M, beta, gamma, Nr=Nr, rng=rng)
        A_mr = precodificador_mr(G_hat, gamma)
        A_zf = precodificador_zf(G_hat, gamma)

        r_erg_mr = taxa_ergodica_genie(G, A_mr, rho_d, eta, tau_d, tau_c)
        r_erg_zf = taxa_ergodica_genie(G, A_zf, rho_d, eta, tau_d, tau_c)

        soma_erg_mr[d_idx] = np.sum(r_erg_mr)
        soma_erg_zf[d_idx] = np.sum(r_erg_zf)

        if guardar_taxas_usuarios:
            taxas_lb_mr_u[d_idx] = r_lb_mr
            taxas_lb_zf_u[d_idx] = r_lb_zf
            taxas_erg_mr_u[d_idx] = r_erg_mr
            taxas_erg_zf_u[d_idx] = r_erg_zf

    resultado = {
        "M": int(M),
        "K": int(K),
        "tau_c": int(tau_c),
        "tau_p": int(tau_p),
        "tau_d": int(tau_d),
        "se_lb_mr": float(np.mean(soma_lb_mr)),
        "se_lb_zf": float(np.mean(soma_lb_zf)),
        "se_erg_mr": float(np.mean(soma_erg_mr)),
        "se_erg_zf": float(np.mean(soma_erg_zf)),
        "se_user_lb_mr": float(np.mean(soma_lb_mr) / K),
        "se_user_lb_zf": float(np.mean(soma_lb_zf) / K),
        "se_user_erg_mr": float(np.mean(soma_erg_mr) / K),
        "se_user_erg_zf": float(np.mean(soma_erg_zf) / K),
        "razao_lb_erg_mr_pct": float(100.0 * np.mean(soma_lb_mr) / np.mean(soma_erg_mr)),
        "razao_lb_erg_zf_pct": float(100.0 * np.mean(soma_lb_zf) / np.mean(soma_erg_zf)),
        "qualidade_est_media": float(np.mean(qualidade_est)),
        "qualidade_est_mediana": float(np.median(qualidade_est)),
        "qualidade_est_p05": float(np.percentile(qualidade_est, 5)),
    }

    if guardar_taxas_usuarios:
        resultado["taxas_usuarios"] = {
            "lb_mr": taxas_lb_mr_u.ravel(),
            "lb_zf": taxas_lb_zf_u.ravel(),
            "erg_mr": taxas_erg_mr_u.ravel(),
            "erg_zf": taxas_erg_zf_u.ravel(),
        }

    return resultado


def executar_validacao(pasta_saida):
    """
    Reproduz a comparação geométrica (distribuição uniforme na área vs. no raio)
    e o cenário de calibração com beta_k = 1, verificando ainda a equivalência
    entre geração via pilotos (Forma A) e decomposição direta (Forma B).
    """
    print("\n--- Etapa 0: Validação de Geometria e Calibração do Simulador ---")
    rng_geo = np.random.default_rng(2026)
    R = PARAMETROS_BASE["R"]
    r_min = PARAMETROS_BASE["r_min"]

    _, _, x_area, y_area = sortear_posicoes_anel(250, R=R, r_min=r_min, rng=rng_geo)
    _, _, x_raio, y_raio = sortear_posicoes_raio_uniforme(250, R=R, r_min=r_min, rng=rng_geo)

    # Cenário de referência (beta_k = 1, K = 10, tau_p = K, rho_u = 0 dB, rho_d = 10 dB)
    K_ref = 10
    tau_p_ref = K_ref
    rho_u_ref = db_para_linear(0.0)
    rho_d_ref = db_para_linear(10.0)
    beta_ref = np.ones(K_ref)
    gamma_ref = variancia_estimativa_mmse(beta_ref, tau_p_ref, rho_u_ref)
    eta_ref = controle_potencia_uniforme(K_ref)

    M_cont = np.arange(11, 401)
    se_lb_mr_cont = [
        float(np.sum(taxa_alcancavel(sinr_endurecimento_mr(m, rho_d_ref, beta_ref, gamma_ref, eta_ref), 1, 1, False)))
        for m in M_cont
    ]
    se_lb_zf_cont = [
        float(np.sum(taxa_alcancavel(sinr_endurecimento_zf(m, K_ref, rho_d_ref, beta_ref, gamma_ref, eta_ref), 1, 1, False)))
        for m in M_cont
    ]

    M_mc = [12, 16, 20, 30, 50, 75, 100, 150, 200, 300, 400]
    Nr_val = 2000
    se_erg_mr_mc = []
    se_erg_zf_mc = []
    rng_val = np.random.default_rng(101)

    for m in M_mc:
        G_hat, G = gerar_canais_mmse_direto(m, beta_ref, gamma_ref, Nr=Nr_val, rng=rng_val)
        A_mr = precodificador_mr(G_hat, gamma_ref)
        A_zf = precodificador_zf(G_hat, gamma_ref)
        r_mr = taxa_ergodica_genie(G, A_mr, rho_d_ref, eta_ref, 1, 1, incluir_fator_tdd=False)
        r_zf = taxa_ergodica_genie(G, A_zf, rho_d_ref, eta_ref, 1, 1, incluir_fator_tdd=False)
        se_erg_mr_mc.append(float(np.sum(r_mr)))
        se_erg_zf_mc.append(float(np.sum(r_zf)))

    # Verificação cruzada Forma A vs. Forma B em M = 100
    rng_ab = np.random.default_rng(777)
    G_hat_a, G_a = gerar_canais_via_observacao(100, beta_ref, tau_p_ref, rho_u_ref, Nr=3000, rng=rng_ab)
    G_hat_b, G_b = gerar_canais_mmse_direto(100, beta_ref, gamma_ref, Nr=3000, rng=rng_ab)
    se_a_mr = float(np.sum(taxa_ergodica_genie(G_a, precodificador_mr(G_hat_a, gamma_ref), rho_d_ref, eta_ref, 1, 1, False)))
    se_b_mr = float(np.sum(taxa_ergodica_genie(G_b, precodificador_mr(G_hat_b, gamma_ref), rho_d_ref, eta_ref, 1, 1, False)))
    se_a_zf = float(np.sum(taxa_ergodica_genie(G_a, precodificador_zf(G_hat_a, gamma_ref), rho_d_ref, eta_ref, 1, 1, False)))
    se_b_zf = float(np.sum(taxa_ergodica_genie(G_b, precodificador_zf(G_hat_b, gamma_ref), rho_d_ref, eta_ref, 1, 1, False)))

    print(f"Verificação Forma A vs. Forma B (M=100, beta=1):")
    print(f"  MR: Forma A = {se_a_mr:.3f} | Forma B = {se_b_mr:.3f} bits/s/Hz")
    print(f"  ZF: Forma A = {se_a_zf:.3f} | Forma B = {se_b_zf:.3f} bits/s/Hz")

    # Figura 1: 2 painéis (geometria uniforme na área e calibração beta_k = 1)
    fig, axs = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})
    ang = np.linspace(0.0, 2.0 * np.pi, 300)

    axs[0].plot(R * np.cos(ang), R * np.sin(ang), color="#111827", linewidth=1.4, label=r"$R = 500$ m")
    axs[0].plot(r_min * np.cos(ang), r_min * np.sin(ang), color="#dc2626", linestyle="--", linewidth=1.1, label=r"$r_{\min} = 35$ m")
    axs[0].scatter(x_area, y_area, s=13, color="#1f77b4", alpha=0.85, edgecolors="none", label="250 posições (ilustração)")
    axs[0].scatter([0], [0], s=42, color="#dc2626", marker="s", zorder=5, label="BS")
    axs[0].set_aspect("equal", "box")
    axs[0].set_xlim([-550, 550])
    axs[0].set_ylim([-550, 550])
    axs[0].set_xlabel("$x$ (m)", fontsize=10.5)
    axs[0].set_ylabel("$y$ (m)", fontsize=10.5)
    axs[0].set_title(r"Distribuição Uniforme na Área do Anel ($R=500$ m, $r_{\min}=35$ m)", fontsize=11.0, fontweight="bold")
    axs[0].grid(True, linestyle=":", alpha=0.5)
    axs[0].legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    axs[1].plot(M_cont, se_lb_zf_cont, color="#1f77b4", linewidth=2.0, label="ZF, endurecimento (LB)")
    axs[1].plot(M_mc, se_erg_zf_mc, "s", color="#1f77b4", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="ZF, genie-aided (MC)")
    axs[1].plot(M_cont, se_lb_mr_cont, color="#d62728", linewidth=2.0, linestyle="--", label="MR, endurecimento (LB)")
    axs[1].plot(M_mc, se_erg_mr_mc, "o", color="#d62728", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="MR, genie-aided (MC)")
    axs[1].set_title(r"Calibração ($\beta_k = 1$, $K = 10$, $\rho_u = 0$ dB, $\rho_d = 10$ dB)", fontsize=11.2, fontweight="bold")
    axs[1].set_xlabel("Número de antenas $M$", fontsize=10.5)
    axs[1].set_ylabel("Eficiência espectral total (bits/s/Hz)", fontsize=10.5)
    axs[1].set_xlim([10, 410])
    axs[1].set_ylim([0, 82])
    axs[1].grid(True, linestyle=":", alpha=0.6)
    axs[1].legend(loc="lower right", fontsize=9.0)

    plt.tight_layout()
    caminho = os.path.join(pasta_saida, "Fig1_Validacao_Geometria_e_Calibracao.png")
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {caminho}")

    return {
        "forma_a_vs_b_M100": {
            "mr_forma_a": se_a_mr,
            "mr_forma_b": se_b_mr,
            "zf_forma_a": se_a_zf,
            "zf_forma_b": se_b_zf,
        },
        "calibracao_beta1": {
            "M": M_mc,
            "mr_lb": [se_lb_mr_cont[m - 11] for m in M_mc],
            "mr_erg": se_erg_mr_mc,
            "zf_lb": [se_lb_zf_cont[m - 11] for m in M_mc],
            "zf_erg": se_erg_zf_mc,
        },
    }


def executar_analise_1_antenas(pasta_saida):
    """
    Análise 1: desempenho no cenário celular completo em função de M.
    Avalia ganho de arranjo, aproximação do limitante por endurecimento e CDF por usuário.
    """
    print("\n--- Análise 1: Variação do Número de Antenas M ---")
    M_lista = [16, 32, 64, 128, 256]
    M_cdf = {16, 64, 256}
    resultados = []
    cdfs = {}

    for idx, M in enumerate(M_lista):
        res = avaliar_cenario_celular(
            M=M,
            K=PARAMETROS_BASE["K"],
            tau_c=PARAMETROS_BASE["tau_c"],
            R=PARAMETROS_BASE["R"],
            r_min=PARAMETROS_BASE["r_min"],
            fc=PARAMETROS_BASE["fc"],
            n=PARAMETROS_BASE["n"],
            sigma_sh=PARAMETROS_BASE["sigma_sh"],
            Pd_dbm=PARAMETROS_BASE["Pd_dbm"],
            Pu_dbm=PARAMETROS_BASE["Pu_dbm"],
            B=PARAMETROS_BASE["B"],
            NF_db=PARAMETROS_BASE["NF_db"],
            Nd=PARAMETROS_BASE["Nd"],
            Nr=PARAMETROS_BASE["Nr"],
            seed=1000 + idx,
            guardar_taxas_usuarios=(M in M_cdf),
        )
        if M in M_cdf:
            cdfs[M] = res.pop("taxas_usuarios")
        resultados.append(res)
        print(
            f"  M={M:3d} | MR: LB={res['se_lb_mr']:5.2f}, Erg={res['se_erg_mr']:5.2f} ({res['razao_lb_erg_mr_pct']:5.1f}%) "
            f"| ZF: LB={res['se_lb_zf']:5.2f}, Erg={res['se_erg_zf']:5.2f} ({res['razao_lb_erg_zf_pct']:5.1f}%)"
        )

    M_arr = np.array([r["M"] for r in resultados])
    lb_mr = np.array([r["se_lb_mr"] for r in resultados])
    erg_mr = np.array([r["se_erg_mr"] for r in resultados])
    lb_zf = np.array([r["se_lb_zf"] for r in resultados])
    erg_zf = np.array([r["se_erg_zf"] for r in resultados])
    raz_mr = np.array([r["razao_lb_erg_mr_pct"] for r in resultados])
    raz_zf = np.array([r["razao_lb_erg_zf_pct"] for r in resultados])

    # Percentis das taxas por usuário (p5 e mediana) para tabela do relatório
    resumo_cdf = {}
    for m_val, dados in cdfs.items():
        resumo_cdf[str(m_val)] = {
            "mr_erg_p05": float(np.percentile(dados["erg_mr"], 5)),
            "mr_erg_p50": float(np.percentile(dados["erg_mr"], 50)),
            "zf_erg_p05": float(np.percentile(dados["erg_zf"], 5)),
            "zf_erg_p50": float(np.percentile(dados["erg_zf"], 50)),
        }

    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)

    # (a) Eficiência espectral total vs M
    axs[0].plot(M_arr, lb_zf, "-", color="#1f77b4", linewidth=2.0, label="ZF (Endurecimento)")
    axs[0].plot(M_arr, erg_zf, "s", color="#1f77b4", markerfacecolor="none", markersize=7, markeredgewidth=1.5, label="ZF (Genie-aided)")
    axs[0].plot(M_arr, lb_mr, "--", color="#d62728", linewidth=2.0, label="MR (Endurecimento)")
    axs[0].plot(M_arr, erg_mr, "o", color="#d62728", markerfacecolor="none", markersize=7, markeredgewidth=1.5, label="MR (Genie-aided)")
    axs[0].set_title("Eficiência Espectral Total vs. $M$", fontsize=11.5, fontweight="bold")
    axs[0].set_xlabel("Número de antenas $M$", fontsize=10.5)
    axs[0].set_ylabel("Eficiência espectral total (bits/s/Hz)", fontsize=10.5)
    axs[0].set_xticks(M_lista)
    axs[0].grid(True, linestyle=":", alpha=0.6)
    axs[0].legend(loc="lower right", fontsize=8.8)

    # (b) Razão LB / Erg (%) vs M
    axs[1].plot(M_arr, raz_zf, "s-", color="#1f77b4", linewidth=1.9, markersize=6, label=r"ZF ($R^{\mathrm{LB}} / R^{\mathrm{erg}}$)")
    axs[1].plot(M_arr, raz_mr, "o--", color="#d62728", linewidth=1.9, markersize=6, label=r"MR ($R^{\mathrm{LB}} / R^{\mathrm{erg}}$)")
    axs[1].axhline(100.0, color="#374151", linestyle=":", linewidth=1.2)
    axs[1].set_title("Aproximação do Limitante por Endurecimento", fontsize=11.5, fontweight="bold")
    axs[1].set_xlabel("Número de antenas $M$", fontsize=10.5)
    axs[1].set_ylabel(r"Razão $R^{\mathrm{LB}} / R^{\mathrm{erg}}$ (\%)", fontsize=10.5)
    axs[1].set_xticks(M_lista)
    axs[1].set_ylim([75, 102])
    axs[1].grid(True, linestyle=":", alpha=0.6)
    axs[1].legend(loc="lower right", fontsize=9.0)

    # (c) CDF da taxa por usuário (M = 16, 64, 256)
    cores_m = {16: "#d62728", 64: "#ff7f0e", 256: "#1f77b4"}
    for m_val in [16, 64, 256]:
        r_zf_ord = np.sort(cdfs[m_val]["erg_zf"])
        r_mr_ord = np.sort(cdfs[m_val]["erg_mr"])
        prob = np.linspace(0.0, 1.0, r_zf_ord.size, endpoint=True)
        axs[2].plot(r_zf_ord, prob, "-", color=cores_m[m_val], linewidth=1.9, label=f"ZF, $M={m_val}$")
        axs[2].plot(r_mr_ord, prob, "--", color=cores_m[m_val], linewidth=1.6, label=f"MR, $M={m_val}$")

    axs[2].set_title("CDF da Taxa por Usuário (Genie-aided)", fontsize=11.5, fontweight="bold")
    axs[2].set_xlabel("Taxa por usuário $R_k$ (bits/s/Hz)", fontsize=10.5)
    axs[2].set_ylabel("Probabilidade acumulada (CDF)", fontsize=10.5)
    axs[2].set_xlim([0, 14])
    axs[2].set_ylim([0, 1.02])
    axs[2].grid(True, linestyle=":", alpha=0.6)
    axs[2].legend(loc="lower right", fontsize=8.5, ncol=2)

    plt.tight_layout()
    caminho = os.path.join(pasta_saida, "Fig2_Analise1_Antenas_M.png")
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {caminho}")

    return {"curva_M": resultados, "resumo_cdf": resumo_cdf}


def executar_analise_2_carga_e_coerencia(pasta_saida):
    """
    Análise 2: impacto da carga de usuários K (com M=100, tau_c=200) e da
    duração do intervalo de coerência tau_c (mobilidade e overhead de pilotos).
    """
    print("\n--- Análise 2: Carga de Usuários K e Intervalo de Coerência tau_c ---")
    M_fixo = PARAMETROS_BASE["M"]
    K_lista = [2, 5, 10, 15, 20, 30, 40, 50]
    res_K = []

    print("  Varredura em K (M=100, tau_c=200):")
    for idx, K in enumerate(K_lista):
        res = avaliar_cenario_celular(
            M=M_fixo,
            K=K,
            tau_c=PARAMETROS_BASE["tau_c"],
            R=PARAMETROS_BASE["R"],
            r_min=PARAMETROS_BASE["r_min"],
            fc=PARAMETROS_BASE["fc"],
            n=PARAMETROS_BASE["n"],
            sigma_sh=PARAMETROS_BASE["sigma_sh"],
            Pd_dbm=PARAMETROS_BASE["Pd_dbm"],
            Pu_dbm=PARAMETROS_BASE["Pu_dbm"],
            B=PARAMETROS_BASE["B"],
            NF_db=PARAMETROS_BASE["NF_db"],
            Nd=PARAMETROS_BASE["Nd"],
            Nr=PARAMETROS_BASE["Nr"],
            seed=2000 + idx,
        )
        res_K.append(res)
        print(
            f"    K={K:2d} (M/K={M_fixo/K:5.1f}) | MR: LB={res['se_lb_mr']:5.2f}, Erg={res['se_erg_mr']:5.2f} "
            f"| ZF: LB={res['se_lb_zf']:6.2f}, Erg={res['se_erg_zf']:6.2f}"
        )

    # Varredura em tau_c para K=10 e K=30
    tau_c_lista = [50, 100, 200, 500, 1000]
    res_tau_c = {}
    print("  Varredura em tau_c (M=100, K in {10, 30}):")
    for K_c in [10, 30]:
        lista_c = []
        for idx, tc in enumerate(tau_c_lista):
            res = avaliar_cenario_celular(
                M=M_fixo,
                K=K_c,
                tau_c=tc,
                R=PARAMETROS_BASE["R"],
                r_min=PARAMETROS_BASE["r_min"],
                fc=PARAMETROS_BASE["fc"],
                n=PARAMETROS_BASE["n"],
                sigma_sh=PARAMETROS_BASE["sigma_sh"],
                Pd_dbm=PARAMETROS_BASE["Pd_dbm"],
                Pu_dbm=PARAMETROS_BASE["Pu_dbm"],
                B=PARAMETROS_BASE["B"],
                NF_db=PARAMETROS_BASE["NF_db"],
                Nd=PARAMETROS_BASE["Nd"],
                Nr=PARAMETROS_BASE["Nr"],
                seed=2500 + K_c * 10 + idx,
            )
            lista_c.append(res)
            print(
                f"    K={K_c:2d}, tau_c={tc:4d} (tau_d/tau_c={res['tau_d']/tc:.2f}) | "
                f"MR Erg={res['se_erg_mr']:5.2f} | ZF Erg={res['se_erg_zf']:6.2f}"
            )
        res_tau_c[str(K_c)] = lista_c

    K_arr = np.array([r["K"] for r in res_K])
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)

    # (a) Eficiência espectral total vs K
    axs[0].plot(K_arr, [r["se_lb_zf"] for r in res_K], "-", color="#1f77b4", linewidth=2.0, label="ZF (Endurecimento)")
    axs[0].plot(K_arr, [r["se_erg_zf"] for r in res_K], "s", color="#1f77b4", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="ZF (Genie-aided)")
    axs[0].plot(K_arr, [r["se_lb_mr"] for r in res_K], "--", color="#d62728", linewidth=2.0, label="MR (Endurecimento)")
    axs[0].plot(K_arr, [r["se_erg_mr"] for r in res_K], "o", color="#d62728", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="MR (Genie-aided)")
    axs[0].set_title(r"Eficiência Espectral Total vs. $K$ ($M = 100, \tau_c = 200$)", fontsize=11.0, fontweight="bold")
    axs[0].set_xlabel("Número de usuários $K$", fontsize=10.5)
    axs[0].set_ylabel("Eficiência espectral total (bits/s/Hz)", fontsize=10.5)
    axs[0].set_xlim([0, 52])
    axs[0].grid(True, linestyle=":", alpha=0.6)
    axs[0].legend(loc="upper left", fontsize=8.5)

    # (b) Taxa média por usuário vs K
    axs[1].plot(K_arr, [r["se_user_lb_zf"] for r in res_K], "-", color="#1f77b4", linewidth=2.0, label="ZF (Endurecimento)")
    axs[1].plot(K_arr, [r["se_user_erg_zf"] for r in res_K], "s", color="#1f77b4", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="ZF (Genie-aided)")
    axs[1].plot(K_arr, [r["se_user_lb_mr"] for r in res_K], "--", color="#d62728", linewidth=2.0, label="MR (Endurecimento)")
    axs[1].plot(K_arr, [r["se_user_erg_mr"] for r in res_K], "o", color="#d62728", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="MR (Genie-aided)")
    axs[1].set_title(r"Taxa Média por Usuário vs. $K$ ($M = 100, \tau_c = 200$)", fontsize=11.0, fontweight="bold")
    axs[1].set_xlabel("Número de usuários $K$", fontsize=10.5)
    axs[1].set_ylabel("Taxa média por usuário (bits/s/Hz)", fontsize=10.5)
    axs[1].set_xlim([0, 52])
    axs[1].grid(True, linestyle=":", alpha=0.6)
    axs[1].legend(loc="upper right", fontsize=8.5)

    # (c) Eficiência espectral total vs tau_c (escala log em tau_c)
    tc_arr = np.array(tau_c_lista)
    estilos_k = {
        "10": {"cor_zf": "#1f77b4", "cor_mr": "#d62728", "ls": "-"},
        "30": {"cor_zf": "#2ca02c", "cor_mr": "#ff7f0e", "ls": "--"},
    }
    for k_str in ["10", "30"]:
        est = estilos_k[k_str]
        dados_k = res_tau_c[k_str]
        axs[2].plot(tc_arr, [r["se_lb_zf"] for r in dados_k], est["ls"], color=est["cor_zf"], linewidth=2.0, label=f"ZF, $K={k_str}$ (LB)")
        axs[2].plot(tc_arr, [r["se_erg_zf"] for r in dados_k], "s", color=est["cor_zf"], markerfacecolor="none", markersize=6.5, markeredgewidth=1.4)
        axs[2].plot(tc_arr, [r["se_lb_mr"] for r in dados_k], est["ls"], color=est["cor_mr"], linewidth=1.8, label=f"MR, $K={k_str}$ (LB)")
        axs[2].plot(tc_arr, [r["se_erg_mr"] for r in dados_k], "o", color=est["cor_mr"], markerfacecolor="none", markersize=6.5, markeredgewidth=1.4)

    axs[2].plot([], [], "sk", markerfacecolor="none", markersize=6.2, label="Genie-aided (MC)")
    axs[2].set_xscale("log")
    axs[2].set_xticks(tau_c_lista)
    axs[2].set_xticklabels([str(t) for t in tau_c_lista])
    axs[2].set_title(r"Impacto da Mobilidade: $\tau_c \in [50, 1000]$ ($M = 100$)", fontsize=11.0, fontweight="bold")
    axs[2].set_xlabel(r"Intervalo de coerência $\tau_c$ (amostras)", fontsize=10.5)
    axs[2].set_ylabel("Eficiência espectral total (bits/s/Hz)", fontsize=10.5)
    axs[2].grid(True, which="both", linestyle=":", alpha=0.6)
    axs[2].legend(loc="center right", bbox_to_anchor=(0.98, 0.56), fontsize=8.4, framealpha=0.95)

    plt.tight_layout()
    caminho = os.path.join(pasta_saida, "Fig3_Analise2_Usuarios_K_e_Coerencia.png")
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {caminho}")

    return {"curva_K": res_K, "curva_tau_c": res_tau_c}


def executar_analise_3_snr_e_pilotos(pasta_saida):
    """
    Análise 3: regimes de SNR de downlink na borda (rho_d * beta_borda de -10 a 30 dB)
    e efeito da potência de pilotos de uplink P_u (0 a 23 dBm) sobre a estimação.
    """
    print("\n--- Análise 3: Regimes de SNR na Borda e Qualidade da Estimação (P_u) ---")
    snr_borda_lista = [-10, -5, 0, 5, 10, 15, 20, 25, 30]
    _, rho_u_base = snrs_normalizadas(
        Pd_dbm=PARAMETROS_BASE["Pd_dbm"],
        Pu_dbm=PARAMETROS_BASE["Pu_dbm"],
        B=PARAMETROS_BASE["B"],
        NF_db=PARAMETROS_BASE["NF_db"],
    )

    res_snr = []
    print("  Varredura em rho_d * beta_borda (M=100, K=10, P_u=23 dBm):")
    for idx, snr_db in enumerate(snr_borda_lista):
        rho_d_val = rho_d_por_snr_borda(
            snr_db,
            R=PARAMETROS_BASE["R"],
            fc=PARAMETROS_BASE["fc"],
            n=PARAMETROS_BASE["n"],
        )
        res = avaliar_cenario_celular(
            M=PARAMETROS_BASE["M"],
            K=PARAMETROS_BASE["K"],
            tau_c=PARAMETROS_BASE["tau_c"],
            R=PARAMETROS_BASE["R"],
            r_min=PARAMETROS_BASE["r_min"],
            fc=PARAMETROS_BASE["fc"],
            n=PARAMETROS_BASE["n"],
            sigma_sh=PARAMETROS_BASE["sigma_sh"],
            rho_d=rho_d_val,
            rho_u=rho_u_base,
            Nd=PARAMETROS_BASE["Nd"],
            Nr=PARAMETROS_BASE["Nr"],
            seed=3000 + idx,
        )
        res["snr_borda_db"] = snr_db
        res_snr.append(res)
        print(
            f"    SNR_borda={snr_db:3d} dB | MR: LB={res['se_lb_mr']:5.2f}, Erg={res['se_erg_mr']:5.2f} "
            f"| ZF: LB={res['se_lb_zf']:6.2f}, Erg={res['se_erg_zf']:6.2f}"
        )

    Pu_lista = [0, 5, 10, 15, 20, 23]
    res_pu = []
    print("  Varredura em P_u (M=100, K=10, P_d=40 dBm):")
    for idx, pu_dbm in enumerate(Pu_lista):
        res = avaliar_cenario_celular(
            M=PARAMETROS_BASE["M"],
            K=PARAMETROS_BASE["K"],
            tau_c=PARAMETROS_BASE["tau_c"],
            R=PARAMETROS_BASE["R"],
            r_min=PARAMETROS_BASE["r_min"],
            fc=PARAMETROS_BASE["fc"],
            n=PARAMETROS_BASE["n"],
            sigma_sh=PARAMETROS_BASE["sigma_sh"],
            Pd_dbm=PARAMETROS_BASE["Pd_dbm"],
            Pu_dbm=pu_dbm,
            B=PARAMETROS_BASE["B"],
            NF_db=PARAMETROS_BASE["NF_db"],
            Nd=PARAMETROS_BASE["Nd"],
            Nr=PARAMETROS_BASE["Nr"],
            seed=3500 + idx,
        )
        res["Pu_dbm"] = pu_dbm
        res_pu.append(res)
        print(
            f"    P_u={pu_dbm:2d} dBm | E[gamma/beta]={res['qualidade_est_media']:.3f} (p05={res['qualidade_est_p05']:.3f}) "
            f"| MR Erg={res['se_erg_mr']:5.2f} | ZF Erg={res['se_erg_zf']:6.2f}"
        )

    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)

    # (a) Eficiência espectral total vs SNR na borda
    snr_arr = np.array(snr_borda_lista)
    axs[0].plot(snr_arr, [r["se_lb_zf"] for r in res_snr], "-", color="#1f77b4", linewidth=2.0, label="ZF (Endurecimento)")
    axs[0].plot(snr_arr, [r["se_erg_zf"] for r in res_snr], "s", color="#1f77b4", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="ZF (Genie-aided)")
    axs[0].plot(snr_arr, [r["se_lb_mr"] for r in res_snr], "--", color="#d62728", linewidth=2.0, label="MR (Endurecimento)")
    axs[0].plot(snr_arr, [r["se_erg_mr"] for r in res_snr], "o", color="#d62728", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="MR (Genie-aided)")
    axs[0].set_title(r"Regimes de SNR na Borda ($M = 100, K = 10$)", fontsize=11.2, fontweight="bold")
    axs[0].set_xlabel(r"SNR de downlink na borda $\rho_d \beta_{\mathrm{borda}}$ (dB)", fontsize=10.5)
    axs[0].set_ylabel("Eficiência espectral total (bits/s/Hz)", fontsize=10.5)
    axs[0].set_xlim([-11, 31])
    axs[0].grid(True, linestyle=":", alpha=0.6)
    axs[0].legend(loc="upper left", fontsize=8.5)

    # (b) Eficiência espectral total vs Pu
    pu_arr = np.array(Pu_lista)
    axs[1].plot(pu_arr, [r["se_lb_zf"] for r in res_pu], "-", color="#1f77b4", linewidth=2.0, label="ZF (Endurecimento)")
    axs[1].plot(pu_arr, [r["se_erg_zf"] for r in res_pu], "s", color="#1f77b4", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="ZF (Genie-aided)")
    axs[1].plot(pu_arr, [r["se_lb_mr"] for r in res_pu], "--", color="#d62728", linewidth=2.0, label="MR (Endurecimento)")
    axs[1].plot(pu_arr, [r["se_erg_mr"] for r in res_pu], "o", color="#d62728", markerfacecolor="none", markersize=6.8, markeredgewidth=1.5, label="MR (Genie-aided)")
    axs[1].set_title(r"Impacto da Potência de Pilotos $P_u$ ($P_d = 40$ dBm)", fontsize=11.2, fontweight="bold")
    axs[1].set_xlabel(r"Potência de uplink do terminal $P_u$ (dBm)", fontsize=10.5)
    axs[1].set_ylabel("Eficiência espectral total (bits/s/Hz)", fontsize=10.5)
    axs[1].set_xticks(Pu_lista)
    axs[1].grid(True, linestyle=":", alpha=0.6)
    axs[1].legend(loc="lower right", fontsize=8.5)

    # (c) Qualidade da estimação gamma_k / beta_k vs Pu
    axs[2].plot(pu_arr, [r["qualidade_est_media"] for r in res_pu], "o-", color="#1f77b4", linewidth=2.0, markersize=6, label=r"Média $\mathbb{E}[\gamma_k / \beta_k]$")
    axs[2].plot(pu_arr, [r["qualidade_est_mediana"] for r in res_pu], "s--", color="#2ca02c", linewidth=1.8, markersize=6, label="Mediana (percentil 50%)")
    axs[2].plot(pu_arr, [r["qualidade_est_p05"] for r in res_pu], "^:", color="#d62728", linewidth=1.9, markersize=6.5, label="Percentil 5% (borda)")
    axs[2].set_title(r"Qualidade da Estimação MMSE ($\gamma_k / \beta_k$)", fontsize=11.2, fontweight="bold")
    axs[2].set_xlabel(r"Potência de uplink do terminal $P_u$ (dBm)", fontsize=10.5)
    axs[2].set_ylabel(r"Qualidade relativa $\gamma_k / \beta_k$", fontsize=10.5)
    axs[2].set_xticks(Pu_lista)
    axs[2].set_ylim([0.0, 1.05])
    axs[2].grid(True, linestyle=":", alpha=0.6)
    axs[2].legend(loc="upper left", fontsize=8.8)

    plt.tight_layout()
    caminho = os.path.join(pasta_saida, "Fig4_Analise3_SNR_Borda_e_Estima_Pu.png")
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {caminho}")

    return {"curva_snr_borda": res_snr, "curva_Pu": res_pu}


def main():
    t0 = time.time()
    raiz_projeto = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pasta_saida = os.path.join(raiz_projeto, "Resultados_Projeto3")
    os.makedirs(pasta_saida, exist_ok=True)

    # Parâmetros físicos derivados do cenário base
    ruido_dbm = potencia_ruido_dbm(PARAMETROS_BASE["B"], PARAMETROS_BASE["NF_db"])
    rho_d_lin, rho_u_lin = snrs_normalizadas(
        PARAMETROS_BASE["Pd_dbm"],
        PARAMETROS_BASE["Pu_dbm"],
        PARAMETROS_BASE["B"],
        PARAMETROS_BASE["NF_db"],
    )
    pl_rmin = float(perda_percurso_ci_db(PARAMETROS_BASE["r_min"], PARAMETROS_BASE["fc"], PARAMETROS_BASE["n"]))
    pl_R = float(perda_percurso_ci_db(PARAMETROS_BASE["R"], PARAMETROS_BASE["fc"], PARAMETROS_BASE["n"]))
    snr_dl_borda = float(linear_para_db(rho_d_lin) - pl_R)
    snr_ul_borda = float(linear_para_db(rho_u_lin) - pl_R)

    print("=" * 72)
    print(" SIMULAÇÃO MIMO MASSIVO DE ÚNICA CÉLULA (DOWNLINK TDD)")
    print("=" * 72)
    print(f"Ruído térmico: {ruido_dbm:.2f} dBm | rho_d: {linear_para_db(rho_d_lin):.2f} dB | rho_u: {linear_para_db(rho_u_lin):.2f} dB")
    print(f"PL(r_min=35 m): {pl_rmin:.2f} dB | PL(R=500 m): {pl_R:.2f} dB")
    print(f"SNR na borda (sem sombreamento): DL = {snr_dl_borda:.2f} dB | UL = {snr_ul_borda:.2f} dB")
    print(f"Laços Monte Carlo: Nd = {PARAMETROS_BASE['Nd']} sorteios, Nr = {PARAMETROS_BASE['Nr']} realizações/sorteio")

    dados_finais = {
        "parametros_base": PARAMETROS_BASE,
        "resumo_fisico": {
            "ruido_dbm": ruido_dbm,
            "rho_d_db": float(linear_para_db(rho_d_lin)),
            "rho_u_db": float(linear_para_db(rho_u_lin)),
            "pl_rmin_db": pl_rmin,
            "pl_R_db": pl_R,
            "snr_dl_borda_db": snr_dl_borda,
            "snr_ul_borda_db": snr_ul_borda,
        },
    }

    dados_finais["validacao"] = executar_validacao(pasta_saida)
    dados_finais["analise_1"] = executar_analise_1_antenas(pasta_saida)
    dados_finais["analise_2"] = executar_analise_2_carga_e_coerencia(pasta_saida)
    dados_finais["analise_3"] = executar_analise_3_snr_e_pilotos(pasta_saida)

    caminho_json = os.path.join(pasta_saida, "metricas_simulacao.json")
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(dados_finais, f, indent=2, ensure_ascii=False)

    dt = time.time() - t0
    print(f"\nSimulação concluída em {dt:.1f} s.")
    print(f"Métricas salvas em: {caminho_json}")


if __name__ == "__main__":
    main()
