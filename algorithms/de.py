import numpy as np

def algoritmo_genetico_de(
    funcao_fitness,
    dimensao=2,
    tamanho_populacao=50,
    maximo_geracoes=100,
    taxa_mutacao=0.5,
    taxa_crossover=0.9,
    limites=(-1, 1),
    valor_otimo=None,
    tolerancia=1e-2,
    paciencia=20  # número de gerações sem melhora antes de parar
):
    # Inicialização
    populacao = np.random.uniform(limites[0], limites[1], (tamanho_populacao, dimensao))
    valores_fitness = np.array([funcao_fitness(ind) for ind in populacao])
    nfe = tamanho_populacao  # avaliação inicial

    melhor_fitness = np.min(valores_fitness)
    sem_melhora = 0

    for geracao in range(maximo_geracoes):
        nova_populacao = []
        for i in range(tamanho_populacao):
            # Escolhe três indivíduos distintos
            idxs = np.random.choice([j for j in range(tamanho_populacao) if j != i], 3, replace=False)
            a, b, c = populacao[idxs]

            # Mutação diferencial
            mutante = a + taxa_mutacao * (b - c)

            # Crossover binomial
            cruzado = np.copy(populacao[i])
            jrand = np.random.randint(dimensao)
            for j in range(dimensao):
                if np.random.rand() < taxa_crossover or j == jrand:
                    cruzado[j] = mutante[j]

            # Seleção pai-filho
            fitness_cruzado = funcao_fitness(cruzado)
            nfe += 1
            if fitness_cruzado < valores_fitness[i]:
                nova_populacao.append(cruzado)
                valores_fitness[i] = fitness_cruzado
            else:
                nova_populacao.append(populacao[i])

        populacao = np.array(nova_populacao)

        # Critério de parada adaptativo
        melhor_fitness_atual = np.min(valores_fitness)
        if melhor_fitness_atual < melhor_fitness - 1e-8:
            melhor_fitness = melhor_fitness_atual
            sem_melhora = 0
        else:
            sem_melhora += 1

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
