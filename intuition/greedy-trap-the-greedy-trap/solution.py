def best_sentence(first_chances, second_chances):
    # first_chances[i]: chance the sentence starts with word i
    # second_chances[i][j]: chance word j comes next, after word i
    # return [i, j], the most likely sentence
    best_score = -1
    best_pair = None

    for i, first in enumerate(first_chances):
        for j, second in enumerate(second_chances[i]):
            score = first * second

            if score > best_score:
                best_score = score
                best_pair = [i,j]
            
    return best_pair

