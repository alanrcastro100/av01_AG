import numpy as np

def selecao_torneio(populacao, valores_fitness, tamanho_torneio=3):
    candidatos = np.random.choice(len(populacao), tamanho_torneio)
    melhor = min(candidatos, key=lambda i: valores_fitness[i])
    return populacao[melhor]

def crossover_sbx(pai1, pai2, eta=2):
    u = np.random.rand(len(pai1))
    beta = np.where(u <= 0.5, (2*u)**(1/(eta+1)), (1/(2*(1-u)))**(1/(eta+1)))
    filho1 = 0.5*((1+beta)*pai1 + (1-beta)*pai2)
    filho2 = 0.5*((1-beta)*pai1 + (1+beta)*pai2)
    return filho1, filho2

def mutacao_gaussiana(individuo, taxa_mutacao=0.1):
    return individuo + np.random.normal(0, taxa_mutacao, size=len(individuo))

def algoritmo_genetico_sbx(
    funcao_fitness,
    dimensao=2,
    tamanho_populacao=50,
    maximo_geracoes=100,
    taxa_mutacao=0.1,
    limites=(-1, 1),
    valor_otimo=None,
    tolerancia=1e-2,
    paciencia=20  # número de gerações sem melhora antes de parar
):
    # Inicialização da população
    populacao = np.random.uniform(limites[0], limites[1], (tamanho_populacao, dimensao))
    valores_fitness = np.array([funcao_fitness(ind) for ind in populacao])
    nfe = tamanho_populacao  # avaliação inicial

    melhor_fitness = np.min(valores_fitness)
    sem_melhora = 0

    for geracao in range(maximo_geracoes):
        nova_populacao = []
        for _ in range(tamanho_populacao // 2):
            pai1 = selecao_torneio(populacao, valores_fitness)
            pai2 = selecao_torneio(populacao, valores_fitness)
            filho1, filho2 = crossover_sbx(pai1, pai2)
            filho1 = mutacao_gaussiana(filho1, taxa_mutacao)
            filho2 = mutacao_gaussiana(filho2, taxa_mutacao)
            nova_populacao.extend([filho1, filho2])

        novos_valores_fitness = np.array([funcao_fitness(ind) for ind in nova_populacao])
        nfe += tamanho_populacao

        # Elitismo
        melhor_idx = np.argmin(valores_fitness)
        pior_idx = np.argmax(novos_valores_fitness)
        nova_populacao[pior_idx] = populacao[melhor_idx]
        novos_valores_fitness[pior_idx] = valores_fitness[melhor_idx]

        populacao, valores_fitness = np.array(nova_populacao), novos_valores_fitness

        melhor_fitness_atual = np.min(valores_fitness)
        if melhor_fitness_atual < melhor_fitness - 1e-8:
            melhor_fitness = melhor_fitness_atual
            sem_melhora = 0
        else:
            sem_melhora += 1

        # Critério de parada adaptativo
        if sem_melhora >= paciencia:
            print(f"Parando na geração {geracao} por falta de melhora.")
            break

    melhor_solucao = populacao[np.argmin(valores_fitness)]
    melhor_fitness = np.min(valores_fitness)

    sucesso = False
    if valor_otimo is not None:
        if valor_otimo != 0:
            erro_relativo = abs(melhor_fitness - valor_otimo) / abs(valor_otimo)
            if erro_relativo < 0.01:
                sucesso = True
        else:
            # caso especial: ótimo = 0 → erro absoluto
            if abs(melhor_fitness - valor_otimo) < 0.01:
                sucesso = True

    return melhor_solucao, melhor_fitness, nfe, sucesso

