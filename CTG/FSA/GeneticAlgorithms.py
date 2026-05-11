## Genetic Evolutionary Algorithms

# Import Libraries for Gentic algorithm 1
import random
# from sklearn.preprocessing import LabelEncoder
from deap import creator, base, tools, algorithms


# Import Libraries for Common Algorithms starting from 2 - 7

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score

# Basic Common Functions are present
class Basic():
    
    def splitData(self, X, y, testsize = 0.2, randomstate = 0):
        """Splits the datset into training and testing sets."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = testsize, random_state = randomstate)
        return [X_train, X_test, y_train, y_test]
        
        
    def randomForestFitness(self, features, randomness = 42, *args):
        indicies = [index for index, value in enumerate(features) if value == 1]
        # print(features)
        # [1, 1, 0, 1]
        # print(indicies)
        X_selected = self.X.iloc[:,indicies] # Selected Features
        X_train, X_test, y_train, y_test = self.splitData(X_selected, self.y) # Split the data
        
        clf = RandomForestClassifier(n_estimators = 100, random_state = randomness) # Create a Random Forest Classifier
        # print(f"X_train shape : {X_train.shape}\ny_train shape : {y_train.shape}\nData X_train : \n{X_train}\nData y_train : \n{y_train}\n")
        ## Avoid the case when the training set is empty
        try:
            clf.fit(X_train, y_train) # Fit the model based on the training
            y_pred = clf.predict(X_test) # Predict the test set
            accuracy = accuracy_score(y_test, y_pred) # Check with actual data
            # print(accuracy)
            return accuracy
        except:
            return 0
## Features Selection Algorithms
## <===========================>
# 1. DEAP Framwork and MOGA
# 2. Grey Wolf Optimization
# 3. Flower Pollination Algorithm
# 4. Immune Algorithm
# 5. BAT Algorithm
# 6. Artificial Bee Colony Algorithm

# Implements DEAP Frameowrk
class DEAP(Basic):
    
    def __init__ (self, dataset, n_pop = 50, n_gen = 10, model = None):
        self.X = dataset.iloc[:,:-1]
        self.y = dataset.iloc[:,-1]
        self.n_pop = n_pop
        self.n_gen = n_gen
        if not model:
            self.model = self.randomForestFitness
    
    
    def getFitness(self, individual):
        
        if(individual.count(0) != len(individual)):
            cols = [index for index, value in enumerate(individual) if value == 1]
            
            X_parsed = self.X.iloc[:,cols] # Selected Features
            X_subset = pd.get_dummies(X_parsed) # One Hot Encoding
            
            clf = RandomForestClassifier(random_state=42)
            
            return (self.avg(cross_val_score(clf, X_subset, self.y, cv=5)),)
        else:
            return(0,)
        
        
    
    
    def avg(self, l):
        return (sum(l)/float(len(l)))
    
    
    def geneticAlgorithm(self):
        creator.create("FitnessMax", base.Fitness, weights = (1.0,))
        creator.create("Individual", list, fitness = creator.FitnessMax)
        
        toolbox = base.Toolbox()
        toolbox.register("attr_bool", random.randint, 0, 1)
        toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n = self.X.shape[1])
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", self.getFitness)
        toolbox.register("mate", tools.cxOnePoint)
        toolbox.register("mutate", tools.mutFlipBit, indpb = 0.05)
        toolbox.register("select", tools.selTournament, tournsize = 3)
        
        pop = toolbox.population(n = self.n_pop)
        hof = tools.HallOfFame(self.n_pop * self.n_gen)
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("min", np.min)
        stats.register("max", np.max)
        
        pop, log = algorithms.eaSimple(pop, toolbox, cxpb = 0.5, mutpb = 0.2, ngen = self.n_gen, stats = stats, halloffame = hof, verbose = True)
        
        # for i in range(len(hof.items)):
        #     print(f'{hof.items[i].fitness.values[0]} : {hof.items[i]}')
        
        
        self.best_solution = hof.items[0]
        self.best_fitness = hof.items[0].fitness.values[0]
        return [self.best_solution, self.best_fitness]
    
# Implements MOGA
class MOGA(Basic):
    
    def __init__ (self, dataset, n_pop = 10, n_gen = 10, n_obj = 2,model = None):
        self.X = dataset.iloc[:,:-1]
        self.y = dataset.iloc[:,-1]
        self.n_pop = n_pop
        self.n_gen = n_gen
        self.n_obj = n_obj
        if not model:
            self.model = self.randomForestFitness
            
    def evaluate(self, individual):
        return [sum(individual), self.model(individual)]
            
            
    def mogaFramework(self):
        creator.create("FitnessMulti", base.Fitness, weights = (-1.0, -1.0))
        creator.create("Individual", list, fitness = creator.FitnessMulti)
        
        toolbox = base.Toolbox()
        
        toolbox.register("gene", random.randint, 0, 1)
        toolbox.register("individual", tools.initRepeat, creator.Individual,toolbox.gene, n = self.X.shape[1])
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", self.evaluate)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutFlipBit, indpb = 0.1)
        
        toolbox.register("select", tools.selNSGA2)
        random.seed(42)
        population = toolbox.population(n = self.n_pop)
        algorithms.eaMuPlusLambda(population, toolbox, mu = self.n_pop, lambda_ = 2 * self.n_pop, cxpb = 0.7, mutpb = 0.2, ngen = self.n_gen)
        self.pareto_front = tools.sortNondominated(population, len(population), first_front_only = True)[0]
        
        self.best_solution = None
        self.best_fitness = float("-inf")
        for ind in self.pareto_front:
            print(f"F1 : {ind.fitness.values[0]}, Accuracy : {ind.fitness.values[1]}")
            selected_features = [index for index, value in enumerate(ind) if value == 1]
            if self.best_fitness < ind.fitness.values[1]:
                self.best_fitness = ind.fitness.values[1]
                self.best_solution = selected_features
            print(f"Selected Features : {selected_features}")
            
        return [self.best_solution, self.best_fitness]

# Implements  Grey Wolf Optimization
class GWO(Basic):  
    def __init__(self, dataset, threshold = 0.5, n_agents = 30, max_iter = 100, model = None):
        self.X = dataset.iloc[:,:-1]
        self.y = dataset.iloc[:,-1]
        self.n_agents = n_agents
        self.max_iter = max_iter
        self.threshold = threshold
        if not model:
            self.model = self.randomForestFitness
    """     Round 1
    def greyWolfOptimization(self):
        lb = np.array([0] * self.X.shape[1]) # Swa
        ub = np.array([1] * self.X.shape[1])
        dim = self.X.shape[1]
        
        positions = np.random.uniform(low = lb, high = ub, size = (self.n_agents, dim))
        
        alpha_pos = np.zeros(dim)
        alpha_score = float("inf")
        
        beta_pos = np.zeros(dim)
        beta_score = float("inf")
        
        delta_pos = np.zeros(dim)
        delta_score = float("inf")
        
        for iteration in range(self.max_iter):
            for i in range(self.n_agents):
                positions[i] = np.clip(positions[i], lb, ub)
                # print(positions[i])
                
                positions[i][positions[i] > 0.5] = 1
                positions[i][positions[i] < 0.5] = 0
                
                score = self.model(positions[i]) # M
                
                if score < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos
                    beta_score, beta_pos = alpha_score, alpha_pos
                    alpha_score, alpha_pos = score, positions[i]
                elif score < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos
                    beta_score, beta_pos = score, positions[i]
                elif score < delta_score:
                    delta_score, delta_pos = score, positions[i]
                    
            a = 2 - iteration * ((2) / self.max_iter)
            for i in range(self.n_agents):
                for j in range(dim):
                    r1, r2 = np.random.random(), np.random.random()
                    
                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2
                    
                    D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                    X1 = alpha_pos[j] - A1 * D_alpha
                    
                    r1, r2 = np.random.random(), np.random.random()
                    
                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2
                    
                    D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                    X2 = beta_pos[j] - A2 * D_beta
                    
                    r1, r2 = np.random.random(), np.random.random()
                    
                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2
                    
                    D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                    X3 = delta_pos[j] - A3 * D_delta
                    
                    positions[i, j] = (X1 + X2 + X3) / 3
                    
            print(f"Generation : {iteration}, Best Fitness : {alpha_score}")
            
        self.best_solution = alpha_pos
        self.best_fitness = alpha_score
        return [self.best_solution, self.best_fitness]
    """
    
    """     Round 2
    def greyWolfOptimization(self):
        lb = np.array([0] * self.X.shape[1])
        ub = np.array([1] * self.X.shape[1])
        dim = self.X.shape[1]

        alpha_pos = np.zeros(dim)
        alpha_score = float("-inf")

        beta_pos = np.zeros(dim)
        beta_score = float("-inf")

        delta_pos = np.zeros(dim)
        delta_score = float("-inf")

        positions = np.random.uniform(low=lb, high=ub, size=(self.  n_agents, dim))

        for iteration in range(self.max_iter):
            for i in range(self.n_agents):
                # Clip positions to ensure they are within bounds
                positions[i] = np.clip(positions[i], lb, ub)

                positions[i][positions[i] > 0.5] = 1
                positions[i][positions[i] < 0.5] = 0
                # Calculate fitness score # S A for the current position
                score = self.model(positions[i])

                # Update alpha, beta, and delta positions if needed
                if score < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos
                    beta_score, beta_pos = alpha_score, alpha_pos
                    alpha_score, alpha_pos = score, positions[i]
                elif score < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos
                    beta_score, beta_pos = score, positions[i]
                elif score < delta_score:
                    delta_score, delta_pos = score, positions[i] #rup

            a = 2 - iteration * (2 / self.max_iter)
            for i in range(self.n_agents):
                for j in range(dim):
                    r1, r2 = np.random.random(), np.random.random()

                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2

                    D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                    X1 = alpha_pos[j] - A1 * D_alpha

                    r1, r2 = np.random.random(), np.random.random()

                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2

                    D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                    X2 = beta_pos[j] - A2 * D_beta

                    r1, r2 = np.random.random(), np.random.random()

                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2

                    D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                    X3 = delta_pos[j] - A3 * D_delta

                    positions[i, j] = (X1 + X2 + X3) / 3

            print(f"Generation : {iteration}, Best Fitness :    {alpha_score}")

        # Apply binary thresholding to alpha_pos after optimization is  complete
        alpha_pos[alpha_pos > 0.5] = 1
        alpha_pos[alpha_pos <= 0.5] = 0

        self.best_solution = alpha_pos
        self.best_fitness = alpha_score
        return [self.best_solution, self.best_fitness]
    """
    
    def greyWolfOptimization(self):
        lb = np.array([0] * self.X.shape[1])
        ub = np.array([1] * self.X.shape[1])
        dim = self.X.shape[1]

        alpha_pos = np.zeros(dim)
        alpha_score = float("inf")

        beta_pos = np.zeros(dim)
        beta_score = float("inf")

        delta_pos = np.zeros(dim)
        delta_score = float("inf")

        positions = np.random.uniform(low=lb, high=ub, size=(self.  n_agents, dim))

        for iteration in range(self.max_iter):
            for i in range(self.n_agents):
                # Clip positions to ensure they are within bounds
                positions[i] = np.clip(positions[i], lb, ub)

                # Calculate fitness score for the current position
                positions[i][positions[i] > self.threshold] = 1
                positions[i][positions[i]<= self.threshold] = 0
                score = self.model(positions[i])

                # Update alpha, beta, and delta positions if needed
                if score < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos
                    beta_score, beta_pos = alpha_score, alpha_pos
                    alpha_score, alpha_pos = score, positions[i]
                elif score < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos
                    beta_score, beta_pos = score, positions[i]
                elif score < delta_score:
                    delta_score, delta_pos = score, positions[i]

            # Calculate a new decreasing function for the alpha     parameter
            a = np.exp(-iteration / self.max_iter)

            # Calculate the three candidate positions for the current   agent
            X1 = alpha_pos - a * np.random.randn(dim)
            X2 = beta_pos - a * np.random.randn(dim)
            X3 = delta_pos - a * np.random.randn(dim)

            # Update the agent position using a weighted average of the     three candidate positions
            positions[i] = (0.5 * X1 + 0.25 * X2 + 0.25 * X3)

            # Print the current best fitness score
            print(f"Generation : {iteration}, Best Fitness :    {alpha_score}")

        # Apply binary thresholding to alpha_pos after optimization is  complete
        alpha_pos[alpha_pos > self.threshold] = 1
        alpha_pos[alpha_pos <= self.threshold] = 0

        self.best_solution = alpha_pos
        self.best_fitness = alpha_score
        return [self.best_solution, self.best_fitness]

# Implements Flower Pollination Algorithm        
class FPA(Basic):
    
    def __init__(self, dataset, n_flowers, max_gen = 10, p_best = 0.8, p_local = 0.5, alpha = 0.1, model = None):
        self.X = dataset.iloc[:,:-1] # Select all columns except for last one
        self.y = dataset.iloc[:,-1] # Select last column
        self.n_flowers = n_flowers
        self.max_gen = max_gen
        self.p_best = p_best
        self.p_local = p_local
        self.alpha = alpha
        self.features = self.X.shape[1]
        self.flowers = np.random.randint(2, size = (n_flowers, self.features)) # Create a random array of 0s and 1s
        if not model:
            self.model = self.randomForestFitness
        
    def flowerPollinationAlgorithm(self):
        for generation in range(self.max_gen):
            self.fitness_values = np.array([self.model(flower) for flower in self.flowers])
            
            # Find the best flower
            sorted_indices = np.argsort(-self.fitness_values)
            # print(sorted_indices)
            sorted_flowers = self.flowers[sorted_indices]
            # print(sorted_flowers)
            alpha_flower = sorted_flowers[0]
            
            for i in range(self.n_flowers):
                if np.random.rand() < self.p_local:
                    local_flower = sorted_flowers[np.random.randint(1, self.n_flowers)]
                else:
                    local_flower = self.flowers[i]
                    
                new_flower = self.flowers[i] + self.alpha * np.random.uniform(-1, 1, self.features) * (alpha_flower - local_flower)
                # print(new_flower)
                
                new_flower[new_flower > 0] = 1
                new_flower[new_flower < 0] = 0
                # print(new_flower)
                
                new_fitness = self.model(new_flower)
                
                if new_fitness > self.fitness_values[i]:
                    self.flowers[i] = new_flower
                    
            print(f"Generation : {generation}, Best Fitness : {self.fitness_values[0]}")
            
        self.best_flower = self.flowers[0]
        self.best_fitness = self.fitness_values[0]
        return [self.best_flower, self.best_fitness]
        
# Implemetns Immune Algorithm
class IA(Basic):
    def __init__(self, dataset, num_immune_cells = 20, num_clonal_expansions = 10, num_hypermutations = 5, model = None):
        self.X = dataset.iloc[:,:-1]
        self.y = dataset.iloc[:,-1]
        self.num_immune_cells = num_immune_cells
        self.num_clonal_expansions = num_clonal_expansions
        self.num_hypermutations = num_hypermutations
        self.immune_cells = np.random.randint(2, size = (num_immune_cells, self.X.shape[1]))
        if not model:
            self.model = self.randomForestFitness
            
    def ImmuneAlgorithm(self):
        for yay in range(self.num_clonal_expansions):
            clones = []
            for cell in self.immune_cells:
                for _ in range(self.num_hypermutations):
                    clone = cell.copy()
                    for i in range(len(clone)):
                        if np.random.rand() < 0.5:
                            clone[i] = 1 - clone[i]
                    clones.append(clone)
            
            self.fitness_values = np.array([self.model(clone) for clone in clones])
            sorted_indices = np.argsort(-self.fitness_values)
            # sorted_cells = clones[sorted_indices]
            self.immune_cells = [clones[sorted_indices[i]] for i in range(self.num_immune_cells)]
            # self.immune_cells = sorted_cells[:self.num_immune_cells]
            print(f"Generation : {yay}, Best Fitness : {self.fitness_values[0]}")
            
        self.best_solution = self.immune_cells[0]
        self.best_fitness = self.fitness_values[0]
        return [self.best_solution, self.best_fitness]            

# Implements BAT Algotihm
class BAT(Basic):
    
    def __init__(self, dataset, n_bats = 50, max_gen = 10, A = 0.6, r = 0.5, model = None):
        self.X = dataset.iloc[:,:-1]
        self.y = dataset.iloc[:,-1]
        self.n_bats = n_bats
        self.max_gen = max_gen
        self.A = A
        self.r = r
        self.positions = np.random.rand(n_bats, self.X.shape[1])
        self.velocities = np.zeros((n_bats, self.X.shape[1]), dtype = np.float64)
        if not model:
            self.model = self.randomForestFitness
            
    def batAlgorithm(self):
        for j in range(self.n_bats):
            self.positions[j][self.positions[j] > 0.2] = 1
            self.positions[j][self.positions[j] < 0.2] = 0
        for generation in range(self.max_gen):
            self.fitness_values = np.array([self.model(position) for position in self.positions])
            
            sorted_indices = np.argsort(-self.fitness_values)
            sorted_positions = self.positions[sorted_indices]
            
            for i in range(self.n_bats):
                self.velocities[i] += (sorted_positions[0] - self.positions[i]) * self.A
                self.velocities *= self.r
                
                self.positions[i] += self.velocities[i]
                
                if np.random.rand() < self.r:
                    random_walk = np.random.uniform(-1, 1, self.X.shape[1])
                    self.positions[i] += random_walk
                self.positions[i][self.positions[i] > 0.5] = 1
                self.positions[i][self.positions[i] < 0.5] = 0
                
            print(f"Generation : {generation}, Best Fitness : {self.fitness_values[0]}")
            
        self.best_solution = self.positions[0]
        self.best_fitness = self.fitness_values[0]
        return [self.best_solution, self.best_fitness]

# Implements Artificial Bee Colony Algorithm
class ABC(Basic):
    
    def __init__(self, dataset, n_employed = 5, n_onlookers = 5, max_gen = 10, model = None):
        self.X = dataset.iloc[:,:-1]
        self.y = dataset.iloc[:,-1]
        self.n_employed = n_employed
        self.n_onlookers = n_onlookers
        self.max_gen = max_gen
        self.employed_bees = np.random.randint(2, size = (n_employed, self.X.shape[1]))
        self.non_improvement_count = np.zeros(n_employed, dtype = int)
        if not model:
            self.model = self.randomForestFitness
            
    def artificialBeeColony(self):
        for generation in range(self.max_gen):
            self.fitness_values = np.array([self.model(bee) for bee in self.employed_bees])
            
            probabilities = self.fitness_values / np.sum(self.fitness_values)
            
            choosen_indices = np.random.choice(self.n_employed, size = self.n_onlookers, p = probabilities)
            chosen_solutions = self.employed_bees[choosen_indices]
            
            for onlooker_index in range(self.n_onlookers):
                selected_solution = chosen_solutions[onlooker_index]
                new_solution = selected_solution.copy()
                
                different_solution = np.delete(chosen_solutions, onlooker_index, axis = 0)
                selected_diff_solution = different_solution[np.random.choice(len(different_solution))]
                
                crossover_rate = np.random.uniform(0, 1)    
                crossover_mask = np.random.rand(self.X.shape[1]) < crossover_rate
                new_solution[crossover_mask] = selected_diff_solution[crossover_mask]
                
                local_search_rate = np.random.uniform(0, 1)
                local_search_mask = np.random.rand(self.X.shape[1]) < local_search_rate
                new_solution[local_search_mask] = 1 - new_solution[local_search_mask]
                
                new_fitness = self.model(new_solution)
                
                if new_fitness > self.fitness_values[choosen_indices[onlooker_index]]:
                    chosen_solutions[onlooker_index] = new_solution
                    self.fitness_values[choosen_indices[onlooker_index]] = new_fitness
                    
                max_non_improvement = 10
                for employed_index in range(self.n_employed):
                    if self.fitness_values[employed_index] < self.fitness_values.min():
                        best_solution_index = np.argmin(self.fitness_values)
                        self.employed_bees[employed_index] = self.employed_bees[best_solution_index]
                        self.fitness_values[employed_index] = self.fitness_values[best_solution_index]
                    elif self.fitness_values[employed_index] == self.fitness_values.max():
                        self.non_improvement_count[employed_index] += 1
                        if self.non_improvement_count[employed_index] >= max_non_improvement:
                            self.employed_bees[employed_index] = np.random.randint(2, size = self.X.shape[1])
                            self.fitness_values[employed_index] = self.model(self.employed_bees[employed_index])
                            self.non_improvement_count[employed_index] = 0
                
            print(f"Generation : {generation}, Best Fitness : {self.fitness_values.max()}")
            
        self.best_solution = self.employed_bees[np.argmax(self.fitness_values)]
        self.best_fitness = self.fitness_values.max()
        return [self.best_solution, self.best_fitness]
                    