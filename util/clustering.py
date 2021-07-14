import math
import random
import sys
import util.approach2 as approach2


nr_of_clusters = 0 #math.ceil(math.sqrt(len(activities_per_day)))
# potential improvement
max_size_of_cluster = 0 #math.ceil(len(activities_per_day) / nr_of_clusters)


def single_point_crossover(p1, p2):
    new_generation_local = []
    if len(p1) > len(p2):
        n = random.randint(1, len(p1) - 1)
    else:
        n = random.randint(1, len(p2) - 1)

    new_generation_local.append(p1[0:n] + p2[n:])
    new_generation_local.append(p2[0:n] + p1[n:])
    return new_generation_local


class Clustering:
    def __init__(self):
        self.cluster_centers = []
        self.cluster_membership = []
        self.fitness = 0
        self.trW = 0
        self.trB = 0
        self.CH = 0
        self.S = 0

    def cleanup(self):
        self.cluster_membership = []
        self.fitness = 0
        self.trW = 0
        self.trB = 0
        self.CH = 0
        self.S = 0

    def cluster_to_nearest(self, seqences):
        if len(self.cluster_centers) == 0:
            print("ERROR: cluster centers empty")
            return
        for s in range(len(seqences)):
            if s in self.cluster_centers:
                self.cluster_membership.append(-1)
                continue
            min_dist = sys.maxsize
            belongs_to_cluster = nr_of_clusters + 1
            for center in self.cluster_centers:
                d = hamming_distance(seqences[s], seqences[center])
                if min_dist > d:
                    belongs_to_cluster = center
                    min_dist = d
            if not min_dist == sys.maxsize:
                self.trW += min_dist * min_dist
                self.cluster_membership.append(belongs_to_cluster)
        for c in self.cluster_centers:
            members = self.cluster_membership.count(c)
            self.trB += members * (len(seqences[c]) * len(seqences[c]))
        self.CH = (self.trB / (nr_of_clusters - 1)) / (self.trW / (len(seqences) - nr_of_clusters))

    def calculate_silhuette(self, sequences):
        for i in range(len(sequences)):
            a = 0
            na = 0
            b = 0
            nb = 0
            for j in range(len(sequences)):
                if i == j:
                    continue
                if (self.cluster_membership[i] == self.cluster_membership[j]) or (self.cluster_membership[i] == j):
                    na += 1
                    a += hamming_distance(sequences[i], sequences[j])
                if (j in self.cluster_centers) and (self.cluster_membership[i] != j):
                #if (self.cluster_membership[i] != self.cluster_membership[j]) or (self.cluster_membership[i] != j and (j in self.cluster_centers)):
                    b += hamming_distance(sequences[i], sequences[j])
                    # nb += 1
            if na != 0:
                a /= na
            # if nb != 0:
            #     b /= nb
            b /= (nr_of_clusters-1)
            self.S += (b - a)/max(a, b)
        self.S /= nr_of_clusters


def hamming_distance(s1, s2):
    distance = 0
    for i in range(min(len(s1), len(s2))):
        if not s1[i] == s2[i]:
            distance += 1
    # this parameter means that if the lenth is different, distance is bigger
    distance += abs(len(s1) - len(s2)) * 1.25
    return distance


def cluster(sequence):
    global nr_of_clusters
    nr_of_clusters = math.ceil(math.sqrt(len(sequence)))
    size_of_generation = 20

    solutions = []
    for i in range(size_of_generation):
        clustering = Clustering()
        while not len(clustering.cluster_centers) == nr_of_clusters:
            center = random.randint(0, len(sequence)-1)
            if center not in clustering.cluster_centers:
                clustering.cluster_centers.append(center)

        clustering.cluster_to_nearest(sequence)
        solutions.append(clustering)

    pci = 0.9
    pcf = 0.8
    pm_alfa = 0.5
    for gen in range(10):
        solutions.sort(key=lambda tup: tup.CH)
        solutions.reverse()
        new_generation = []
        #elitist save
        set_of_elites = set([tuple(s.cluster_centers) for s in solutions[0:round(len(solutions)*3/10)]])
        if len(set_of_elites)/round(len(solutions)*3/10) <= 0.4:
            for centers in set_of_elites:
                new_clust = Clustering()
                new_clust.cluster_centers = list(centers)
                new_clust.cluster_to_nearest(sequence)
                new_generation.append(new_clust)
            while len(new_generation) < round(len(solutions)*3/10):
                clustering = Clustering()
                while not len(clustering.cluster_centers) == nr_of_clusters:
                    center = random.randint(0, len(sequence) - 1)
                    if center not in clustering.cluster_centers:
                        clustering.cluster_centers.append(center)
                clustering.cluster_to_nearest(sequence)
                new_generation.append(clustering)
        else:
            new_generation = solutions[0:round(len(solutions)*3/10)]
            
        #crossover
        pc = pci - gen/20*(pci - pcf)
        weights = []
        for s in range(len(solutions)):
            weights.append((solutions[s].cluster_centers, len(solutions) - s))
        while len(new_generation) < size_of_generation:
            p1 = approach2.weighted_random(weights)
            p2 = approach2.weighted_random(weights)
            while p1 == p2:
                p2 = approach2.weighted_random(weights)
            if random.randint(1, 10)/10 <= pc:
                children = single_point_crossover(p1, p2)
                for c in children:
                    #option one, order taken into account
                    #app = sum([1 for s in new_generation if s.cluster_centers == c])
                    #option two, regardless of order
                    app = sum([1 for s in new_generation if sorted(s.cluster_centers) == sorted(c)])
                    if app > size_of_generation*2/10:
                        continue
                    if len(set(c)) == len(c):
                        child_clust = Clustering()
                        child_clust.cluster_centers = c
                        child_clust.cluster_to_nearest(sequence)
                        new_generation.append(child_clust)
            #initially i asumed, if crossover doesnt take place, the parents should go to the next generation
            #but this will cause really bad premature convergence
            # else:
            #     first, second = False, False
            #     for s in solutions:
            #         if s.cluster_centers == p1 and first is False:
            #             new_generation.append(s)
            #             first = True
            #         if s.cluster_centers == p2 and second is False:
            #             new_generation.append(s)
            #             second = True
            #         if first and second:
            #             break

        #partial reset
        set_of_new_generation = set([tuple(s.cluster_centers) for s in new_generation])
        if len(set_of_new_generation)/size_of_generation <= 0.4:
            new_generation.clear()
            for centers in set_of_new_generation:
                new_clust = Clustering()
                new_clust.cluster_centers = list(centers)
                new_clust.cluster_to_nearest(sequence)
                new_generation.append(new_clust)
            while len(new_generation) < size_of_generation:
                clustering = Clustering()
                while not len(clustering.cluster_centers) == nr_of_clusters:
                    center = random.randint(0, len(sequence) - 1)
                    if center not in clustering.cluster_centers:
                        clustering.cluster_centers.append(center)
                clustering.cluster_to_nearest(sequence)
                new_generation.append(clustering)

        #mutation
        CH_values = [sol.CH for sol in new_generation]
        fmax = max(CH_values)
        fmin = min(CH_values)
        favg = sum(CH_values)/len(new_generation)
        del CH_values
        for solution in new_generation:
            if solution.CH > favg:
                pm = pm_alfa*(fmax - solution.CH)/(fmax - favg)
            else:
                pm = pm_alfa

            if random.randint(1, 10)/10 <= pm:
                # p = approach2.weighted_random(weights)
                while True:
                    s = random.randint(0, len(sequence)-1)
                    d = random.randint(0, len(solution.cluster_centers)-1)
                    if s not in solution.cluster_centers[0:d]+solution.cluster_centers[d+1:]:
                        solution.cluster_centers[d] = s
                        solution.cleanup()
                        solution.cluster_to_nearest(sequence)
                        break
        solutions.clear()
        solutions = new_generation
        del new_generation
    solutions.sort(key=lambda tup: tup.CH)
    solutions.reverse()
    return solutions[0]


# if __name__ == '__main__':
#     cluster(activities_per_day)