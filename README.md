# 🎾 Decision Support Expert System for Tennis 

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![ML Category](https://img.shields.io/badge/Machine_Learning-Supervised_Learning-orange.svg)](https://en.wikipedia.org/wiki/Supervised_learning)

## 📌 Project Overview

This project is a native, production-grade implementation from scratch of the **CART (Classification and Regression Trees)** algorithm for categorical data. The system ingests historical meteorological datasets and recursively constructs a **Decision Tree** based on **Gini Impurity** to predict whether weather conditions are favorable for playing tennis.

Designed as an **Expert System**, the application transitions from an automated training phase into an interactive Command Line Interface (CLI). Users can input real-time weather attributes to receive an immediate, deterministic decision recommendation.

---

## 🚀 Key Features

* **Pure Python CART Implementation**: Complete core logic engineered manually using only Python's built-in `math` module.
* **Robust Index-Preservation Architecture**: Optimized to eliminate *index-shifting anomalies* during deep recursion branches by utilizing a logical masking technique.
* **Information Theory Evaluation**: Employs the Gini Impurity statistical metric to determine the mathematically optimal split point at each node.
* **Interactive CLI Expert Interface**: User-friendly console wizard that guides the user through attribute insertion.
* **Defensive Exception Handling**: Native protection against missing datasets, unseen/unregistered runtime inputs, and schema mismatches.

---

## 📊 Theoretical & Mathematical Foundation
### 1. Gini Impurity
Gini Impurity measures the frequency with which a randomly chosen element from the set would be incorrectly labeled if it were randomly labeled according to the distribution of labels in the subset. A pure node yields an impurity score of $0$.

$$Gini(D) = 1 - \sum_{i=1}^{C} p_i^2$$

Where:
* $C$ represents the total number of target classes (in this dataset, 2 classes: `Yes` and `No`).
* $p_i$ is the probability (relative frequency) of an element in subset $D$ belonging to class $i$.

### 2. Gini Gain (Information Gain via Gini)
To isolate the optimal splitting attribute, the algorithm computes the weighted impurity of the resulting subsets and subtracts it from the parent node's overall impurity:

$$Gini\_Gain(D, A) = Gini(D) - \sum_{v \in Values(A)} \frac{|D_v|}{|D|} Gini(D_v)$$

Where:
* $D$ is the current parent dataset.
* $A$ is the specific attribute being evaluated (e.g., *Outlook*).
* $D_v$ is the subset of data where attribute $A$ matches value $v$.

The attribute generating the **maximum Gini Gain** is elected as the decision node.

---

## 🏗️ Project Structure & Architecture

### File Map:
* `main.py` - Core execution script housing the algorithm logic, data parsing, and CLI interface.
* `play_tennis.txt` - Historical training dataset (Standard CSV format without headers).

