import random
print("Dakshatha M - 1WA24CS102")
data = [
    [2, 3, 5, 7, 8],
    [3, 4, 6, 8, 9],
    [1, 2, 4, 6, 7],
    [4, 5, 7, 9, 10],
    [2, 4, 5, 7, 9],
    [3, 5, 6, 8, 10]
]

labels = [0, 0, 0, 1, 1, 1]

N = 10
G = 5
Pc = 0.8
Pm = 0.1
T = 20

def fitness(chromosome):
    selected = [i for i in range(G) if chromosome[i] == 1]

    if len(selected) == 0:
        return 1000

    correct = 0

    for row, label in zip(data, labels):
        prediction = 1 if sum(row[i] for i in selected) / len(selected) > 5 else 0

        if prediction == label:
            correct += 1

    accuracy = correct / len(labels)

    return 1 - accuracy + 0.01 * len(selected) / G

population = [
    [random.randint(0, 1) for _ in range(G)]
    for _ in range(N)
]

best_solution = None
best_fitness = float('inf')

for t in range(T):

    scores = [fitness(c) for c in population]

    for i in range(N):
        if scores[i] < best_fitness:
            best_fitness = scores[i]
            best_solution = population[i][:]

    new_population = []

    for _ in range(N):
        p1 = population[scores.index(min(scores))][:]
        p2 = random.choice(population)[:]

        if random.random() < Pc:
            point = random.randint(1, G - 1)
            child = p1[:point] + p2[point:]
        else:
            child = p1[:]

        for j in range(G):
            if random.random() < Pm:
                child[j] = 1 - child[j]

        new_population.append(child)

    population = new_population

print("Best Solution:", best_solution)
print("Selected Features:", [
    "Feature " + str(i + 1)
    for i in range(G) if best_solution[i] == 1
])
print("Number of Selected Features:", sum(best_solution))
print("Best Fitness:", best_fitness)


