import numpy as np

def fitness_cosine_mixture(individuo):
    return -0.1 * np.sum(np.cos(5 * np.pi * individuo)) + np.sum(individuo**2)

# Metadados do problema
DIMENSAO = 2          
LIMITES = (-1, 1)     
VALOR_OTIMO = 0.0     # ótimo global conhecido
