import math


def read_file(file_path):
    with open(file_path, "r") as f:
        dataset = []
        lines = f.readlines()
        for line in lines:
            if line.strip():
                parts = line.strip().split(",")
                dataset.append(parts[1:])
    return dataset


def compute_gini(dataset):
    if not dataset:
        return 0

    target_values = [row[-1] for row in dataset]
    frequencies = {}
    for val in target_values:
        frequencies[val] = frequencies.get(val, 0) + 1

    n = len(dataset)
    impurity = 1.0
    for val in frequencies:
        p = frequencies[val] / n
        impurity -= p ** 2
    return impurity


def split_dataset(dataset, attribute_index):
    subsets = {}
    for row in dataset:
        val = row[attribute_index]
        if val not in subsets:
            subsets[val] = []
        new_row = row.copy()
        new_row[attribute_index] = None
        subsets[val].append(new_row)
    return subsets


def compute_gini_gain(dataset, attribute_index):
    parent_gini = compute_gini(dataset)
    subsets = split_dataset(dataset, attribute_index)

    weighted_gini = 0
    for val in subsets:
        prob = len(subsets[val]) / len(dataset)
        weighted_gini += prob * compute_gini(subsets[val])

    return parent_gini - weighted_gini


def construct_decision_tree(dataset, labels):
    targets = [row[-1] for row in dataset]

    if targets.count(targets[0]) == len(targets):
        return targets[0]

    if all(label is None for label in labels):
        return max(set(targets), key=targets.count)

    best_gain = -1
    best_attr_idx = -1

    for i in range(len(labels)):
        if labels[i] is None:
            continue

        gain = compute_gini_gain(dataset, i)
        if gain > best_gain:
            best_gain = gain
            best_attr_idx = i

    if best_gain <= 0 or best_attr_idx == -1:
        return max(set(targets), key=targets.count)

    best_label = labels[best_attr_idx]
    tree = {best_label: {}}

    new_labels = labels.copy()
    new_labels[best_attr_idx] = None

    subsets = split_dataset(dataset, best_attr_idx)

    for val, subset in subsets.items():
        tree[best_label][val] = construct_decision_tree(subset, new_labels)

    return tree


def predict(tree, sample, labels):
    if not isinstance(tree, dict):
        return tree

    attribute = list(tree.keys())[0]
    if attribute not in labels:
        return "Eroare etichetă"

    attr_idx = labels.index(attribute)
    value = sample[attr_idx]

    if value in tree[attribute]:
        return predict(tree[attribute][value], sample, labels)
    else:
        return "Nu se poate determina (valoare necunoscuta)"


def main():
    global_labels = ["Outlook", "Temp", "Humidity", "Windy"]

    try:
        data_set = read_file("play_tennis.txt")
    except FileNotFoundError:
        print("Eroare: Fisierul 'play_tennis.txt' nu a fost gasit.")
        return

    tree = construct_decision_tree(data_set, global_labels.copy())

    #print("Arborele:", tree)
    print("\n--- Sistem Expert Tenis ---")
    outlook = input("Outlook (Sunny/Overcast/Rain): ")
    temp = input("Temp (Hot/Mild/Cool): ")
    humidity = input("Humidity (High/Normal): ")
    windy = input("Windy (Weak/Strong): ")

    user_input = [outlook, temp, humidity, windy]

    rezultat = predict(tree, user_input, global_labels)

    print(f"\nAr trebui sa joci tenis? -> **{rezultat.upper()}**")


if __name__ == "__main__":
    main()