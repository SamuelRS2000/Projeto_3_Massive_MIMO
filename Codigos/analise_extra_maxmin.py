"""
analise_extra_maxmin.py
Análise complementar: comparação entre controle de potência uniforme (eta_k = 1/K)
e controle de potência Max-Min (Slide 55) no downlink MIMO Massivo de única célula.
"""

import json
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from canal_mimo import (
    gerar_canais_mmse_direto,
    gerar_larga_escala,
    snrs_normalizadas,
    sortear_posicoes_anel,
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


def controle_potencia_maxmin_mr(rho_d, beta, gamma):
    """
    Solução exata do problema Max-Min para MR com pilotos ortogonais (Slide 55):
    impõe SINR_k^MR = nu para todo k e sum_k eta_k = 1.
    """
    pesos = (1.0 + rho_d * beta) / gamma
    return pesos / np.sum(pesos)


def controle_potencia_maxmin_zf(rho_d, beta, gamma):
    """
    Solução exata do problema Max-Min para ZF com pilotos ortogonais (Slide 55):
    impõe SINR_k^ZF = nu para todo k e sum_k eta_k = 1.
    """
    erro_est = np.maximum(beta - gamma, 0.0)
    pesos = (1.0 + rho_d * erro_est) / gamma
    return pesos / np.sum(pesos)


def simular_comparacao_maxmin(M_lista, K=10, tau_c=200, Nd=400, Nr=200, seed=5000):
    R, r_min = 500.0, 35.0
    fc, n, sigma_sh = 2.0e9, 3.0, 8.0
    rho_d, rho_u = snrs_normalizadas(Pd_dbm=40.0, Pu_dbm=23.0, B=20.0e6, NF_db=9.0)
    tau_p = K
    tau_d = tau_c - tau_p
    eta_unif = controle_potencia_uniforme(K)

    resultados = []
    cdf_M100 = None

    for idx, M in enumerate(M_lista):
        rng = np.random.default_rng(seed + idx)
        r_lb = {ch: np.zeros((Nd, K)) for ch in ["mr_u", "mr_mm", "zf_u", "zf_mm"]}
        r_erg = {ch: np.zeros((Nd, K)) for ch in ["mr_u", "mr_mm", "zf_u", "zf_mm"]}

        for d_idx in range(Nd):
            dist, _, _, _ = sortear_posicoes_anel(K, R=R, r_min=r_min, rng=rng)
            beta, _ = gerar_larga_escala(dist, fc=fc, n=n, sigma_sh=sigma_sh, rng=rng)
            gamma = variancia_estimativa_mmse(beta, tau_p=tau_p, rho_u=rho_u)

            eta_mm_mr = controle_potencia_maxmin_mr(rho_d, beta, gamma)
            eta_mm_zf = controle_potencia_maxmin_zf(rho_d, beta, gamma)

            # Forma fechada (endurecimento)
            r_lb["mr_u"][d_idx] = taxa_alcancavel(sinr_endurecimento_mr(M, rho_d, beta, gamma, eta_unif), tau_d, tau_c)
            r_lb["mr_mm"][d_idx] = taxa_alcancavel(sinr_endurecimento_mr(M, rho_d, beta, gamma, eta_mm_mr), tau_d, tau_c)
            r_lb["zf_u"][d_idx] = taxa_alcancavel(sinr_endurecimento_zf(M, K, rho_d, beta, gamma, eta_unif), tau_d, tau_c)
            r_lb["zf_mm"][d_idx] = taxa_alcancavel(sinr_endurecimento_zf(M, K, rho_d, beta, gamma, eta_mm_zf), tau_d, tau_c)

            # Monte Carlo genie-aided (mesmas realizações de canal para comparação pareada)
            G_hat, G = gerar_canais_mmse_direto(M, beta, gamma, Nr=Nr, rng=rng)
            A_mr = precodificador_mr(G_hat, gamma)
            A_zf = precodificador_zf(G_hat, gamma)

            r_erg["mr_u"][d_idx] = taxa_ergodica_genie(G, A_mr, rho_d, eta_unif, tau_d, tau_c)
            r_erg["mr_mm"][d_idx] = taxa_ergodica_genie(G, A_mr, rho_d, eta_mm_mr, tau_d, tau_c)
            r_erg["zf_u"][d_idx] = taxa_ergodica_genie(G, A_zf, rho_d, eta_unif, tau_d, tau_c)
            r_erg["zf_mm"][d_idx] = taxa_ergodica_genie(G, A_zf, rho_d, eta_mm_zf, tau_d, tau_c)

        item = {"M": M}
        for ch in ["mr_u", "mr_mm", "zf_u", "zf_mm"]:
            item[f"{ch}_soma_lb"] = float(np.mean(np.sum(r_lb[ch], axis=1)))
            item[f"{ch}_soma_erg"] = float(np.mean(np.sum(r_erg[ch], axis=1)))
            item[f"{ch}_p05_erg"] = float(np.percentile(r_erg[ch], 5))
            item[f"{ch}_p10_erg"] = float(np.percentile(r_erg[ch], 10))
            item[f"{ch}_p50_erg"] = float(np.percentile(r_erg[ch], 50))
            item[f"{ch}_min_med_erg"] = float(np.mean(np.min(r_erg[ch], axis=1)))

        resultados.append(item)
        print(
            f"M={M:3d} | Soma Erg: MR(U={item['mr_u_soma_erg']:5.2f}, MM={item['mr_mm_soma_erg']:5.2f}) "
            f"ZF(U={item['zf_u_soma_erg']:5.2f}, MM={item['zf_mm_soma_erg']:5.2f}) | "
            f"Min médio/usuário: MR(U={item['mr_u_min_med_erg']:.2f}, MM={item['mr_mm_min_med_erg']:.2f}) "
            f"ZF(U={item['zf_u_min_med_erg']:.2f}, MM={item['zf_mm_min_med_erg']:.2f}) | "
            f"p5%: MR(U={item['mr_u_p05_erg']:.2f}, MM={item['mr_mm_p05_erg']:.2f}) "
            f"ZF(U={item['zf_u_p05_erg']:.2f}, MM={item['zf_mm_p05_erg']:.2f})"
        )

        if M == 100:
            cdf_M100 = {ch: r_erg[ch].ravel() for ch in ["mr_u", "mr_mm", "zf_u", "zf_mm"]}

    return resultados, cdf_M100


def main():
    t0 = time.time()
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pasta = os.path.join(raiz, "Resultados_Projeto3")
    os.makedirs(pasta, exist_ok=True)

    M_lista = [16, 32, 64, 100, 128, 256]
    print("--- Análise Complementar: Controle de Potência Uniforme vs. Max-Min ---")
    res, cdf_100 = simular_comparacao_maxmin(M_lista, K=10, tau_c=200, Nd=400, Nr=200)

    # Figura panorâmica 1x3
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)

    # (a) CDF da taxa por usuário em M = 100
    for ch, cor, ls, lab in [
        ("zf_u", "#1f77b4", "-", "ZF Uniforme"),
        ("zf_mm", "#1f77b4", "--", "ZF Max-Min"),
        ("mr_u", "#d62728", "-", "MR Uniforme"),
        ("mr_mm", "#d62728", "--", "MR Max-Min"),
    ]:
        vals = np.sort(cdf_100[ch])
        prob = np.linspace(0.0, 1.0, vals.size, endpoint=True)
        axs[0].plot(vals, prob, color=cor, linestyle=ls, linewidth=2.0, label=lab)
    axs[0].axhline(0.05, color="#64748B", linestyle=":", linewidth=1.1, label="Percentil 5%")
    axs[0].set_title(r"CDF da Taxa por Usuário ($M = 100, K = 10$)", fontsize=11.3, fontweight="bold")
    axs[0].set_xlabel(r"Taxa por usuário $R_k^{\mathrm{erg}}$ (bits/s/Hz)", fontsize=10.5)
    axs[0].set_ylabel("Probabilidade acumulada (CDF)", fontsize=10.5)
    axs[0].set_xlim([0, 12])
    axs[0].set_ylim([0, 1.02])
    axs[0].grid(True, linestyle=":", alpha=0.6)
    axs[0].legend(loc="lower right", fontsize=8.6)

    # (b) Taxa mínima média por célula (pior usuário) vs M
    M_arr = [r["M"] for r in res]
    axs[1].plot(M_arr, [r["zf_mm_min_med_erg"] for r in res], "s--", color="#1f77b4", lw=2.0, ms=6.2, label="ZF Max-Min")
    axs[1].plot(M_arr, [r["zf_u_min_med_erg"] for r in res], "s-", color="#1f77b4", mfc="white", lw=1.8, ms=6.2, label="ZF Uniforme")
    axs[1].plot(M_arr, [r["mr_mm_min_med_erg"] for r in res], "o--", color="#d62728", lw=2.0, ms=6.2, label="MR Max-Min")
    axs[1].plot(M_arr, [r["mr_u_min_med_erg"] for r in res], "o-", color="#d62728", mfc="white", lw=1.8, ms=6.2, label="MR Uniforme")
    axs[1].set_title("Taxa Média do Pior Usuário na Célula vs. $M$", fontsize=11.3, fontweight="bold")
    axs[1].set_xlabel("Número de antenas $M$", fontsize=10.5)
    axs[1].set_ylabel(r"$\mathbb{E}[\min_k R_k^{\mathrm{erg}}]$ (bits/s/Hz)", fontsize=10.5)
    axs[1].set_xticks([16, 32, 64, 128, 256])
    axs[1].grid(True, linestyle=":", alpha=0.6)
    axs[1].legend(loc="upper left", fontsize=8.8)

    # (c) Eficiência espectral total (taxa soma) vs M
    axs[2].plot(M_arr, [r["zf_u_soma_erg"] for r in res], "s-", color="#1f77b4", mfc="white", lw=1.9, ms=6.2, label="ZF Uniforme")
    axs[2].plot(M_arr, [r["zf_mm_soma_erg"] for r in res], "s--", color="#1f77b4", lw=2.0, ms=6.2, label="ZF Max-Min")
    axs[2].plot(M_arr, [r["mr_u_soma_erg"] for r in res], "o-", color="#d62728", mfc="white", lw=1.9, ms=6.2, label="MR Uniforme")
    axs[2].plot(M_arr, [r["mr_mm_soma_erg"] for r in res], "o--", color="#d62728", lw=2.0, ms=6.2, label="MR Max-Min")
    axs[2].set_title("Eficiência Espectral Total (Taxa Soma) vs. $M$", fontsize=11.3, fontweight="bold")
    axs[2].set_xlabel("Número de antenas $M$", fontsize=10.5)
    axs[2].set_ylabel("Eficiência espectral total (bits/s/Hz)", fontsize=10.5)
    axs[2].set_xticks([16, 32, 64, 128, 256])
    axs[2].grid(True, linestyle=":", alpha=0.6)
    axs[2].legend(loc="upper left", fontsize=8.8)

    plt.tight_layout()
    caminho_fig = os.path.join(pasta, "Fig5_Extra_Controle_Potencia_MaxMin.png")
    fig.savefig(caminho_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)

    caminho_json = os.path.join(pasta, "metricas_maxmin.json")
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    print(f"Salvo: {caminho_fig} ({time.time()-t0:.1f} s)")


if __name__ == "__main__":
    main()
