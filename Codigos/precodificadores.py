"""
precodificadores.py
Precodificação linear no downlink (MR e ZF), cálculo do limitante inferior por
endurecimento do canal e avaliação da taxa ergódica (genie-aided) por Monte Carlo.
"""

import numpy as np


def controle_potencia_uniforme(K):
    """
    Alocação uniforme de potência no downlink: eta_k = 1 / K.
    """
    return np.full(K, 1.0 / float(K), dtype=float)


def sinr_endurecimento_mr(M, rho_d, beta, gamma, eta):
    """
    SINR efetiva em forma fechada para precodificação MR com pilotos ortogonais.
    """
    beta_arr = np.asarray(beta, dtype=float)
    gamma_arr = np.asarray(gamma, dtype=float)
    eta_arr = np.asarray(eta, dtype=float)
    soma_eta = np.sum(eta_arr)
    return (M * rho_d * gamma_arr * eta_arr) / (1.0 + rho_d * beta_arr * soma_eta)


def sinr_endurecimento_zf(M, K, rho_d, beta, gamma, eta):
    """
    SINR efetiva em forma fechada para precodificação ZF com pilotos ortogonais (M > K).
    """
    if M <= K:
        raise ValueError(f"Precodificação ZF requer M > K (recebido M={M}, K={K}).")

    beta_arr = np.asarray(beta, dtype=float)
    gamma_arr = np.asarray(gamma, dtype=float)
    eta_arr = np.asarray(eta, dtype=float)
    soma_eta = np.sum(eta_arr)
    erro_est = np.maximum(beta_arr - gamma_arr, 0.0)
    return ((M - K) * rho_d * gamma_arr * eta_arr) / (1.0 + rho_d * erro_est * soma_eta)


def taxa_alcancavel(sinr, tau_d, tau_c, incluir_fator_tdd=True):
    """
    Taxa alcançável por usuário (bits/s/Hz) a partir da SINR efetiva.
    """
    fator = (tau_d / float(tau_c)) if incluir_fator_tdd else 1.0
    return fator * np.log2(1.0 + sinr)


def precodificador_mr(G_hat, gamma):
    """
    Constrói a matriz de precodificação MR: A_MR = (1 / sqrt(M)) * G_hat^* * D_gamma^(-1/2).
    Entrada G_hat com forma (Nr, M, K).
    """
    M = G_hat.shape[1]
    inv_sqrt_gamma = 1.0 / np.sqrt(np.asarray(gamma, dtype=float))
    return np.conj(G_hat) * (inv_sqrt_gamma[None, None, :] / np.sqrt(M))


def precodificador_zf(G_hat, gamma):
    """
    Constrói a matriz de precodificação ZF:
    A_ZF = sqrt(M - K) * G_hat^* * (G_hat^T * G_hat^*)^(-1) * D_gamma^(1/2).

    A normalização prévia H_norm = G_hat * D_gamma^(-1/2) preserva exatamente a expressão
    matricial e evita mal-condicionamento numérico quando beta_k varia muitas décadas.
    """
    Nr, M, K = G_hat.shape
    if M <= K:
        raise ValueError(f"Precodificação ZF requer M > K (recebido M={M}, K={K}).")

    inv_sqrt_gamma = 1.0 / np.sqrt(np.asarray(gamma, dtype=float))
    H_norm = G_hat * inv_sqrt_gamma[None, None, :]

    # H_norm^T * H_norm^* é Hermitiana (mas não simétrica): (gram^T) * A_zf^T = H_conj^T
    H_conj = np.conj(H_norm)
    gram = np.matmul(np.transpose(H_norm, (0, 2, 1)), H_conj)

    rhs = np.transpose(H_conj, (0, 2, 1))
    sol = np.linalg.solve(np.transpose(gram, (0, 2, 1)), rhs)
    A_zf = np.sqrt(M - K) * np.transpose(sol, (0, 2, 1))
    return A_zf


def taxa_ergodica_genie(G, A, rho_d, eta, tau_d, tau_c, incluir_fator_tdd=True):
    """
    Calcula a taxa ergódica (genie-aided) por usuário em bits/s/Hz sobre Nr realizações.
    E = G^T * A tem forma (Nr, K, K), com [E]_{k, k'} = g_k^T * a_{k'}.
    """
    eta_arr = np.asarray(eta, dtype=float)
    E = np.matmul(np.transpose(G, (0, 2, 1)), A)
    pot_efetiva = rho_d * (np.abs(E) ** 2) * eta_arr[None, None, :]

    sinal = np.diagonal(pot_efetiva, axis1=1, axis2=2)
    interferencia = np.sum(pot_efetiva, axis=2) - sinal
    sinr_inst = sinal / (1.0 + interferencia)

    fator = (tau_d / float(tau_c)) if incluir_fator_tdd else 1.0
    return fator * np.mean(np.log2(1.0 + sinr_inst), axis=0)
