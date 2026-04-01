# Reconnaissance de Chiffres Manuscrits

## Description

Ce projet implémente un système de reconnaissance de chiffres manuscrits utilisant l'apprentissage automatique et le deep learning. Il combine plusieurs approches d'algorithmes de classification et compare leurs performances pour identifier les chiffres (0-9) à partir du dataset MNIST.

C'est un projet pédagogique idéal qui couvre :
- La manipulation et le prétraitement de données d'images
- L'implémentation d'algorithmes de classification classique (Régression Logistique, SVM, KNN)
- La construction de réseaux de neurones convolutifs (CNN) avec Keras/TensorFlow
- L'évaluation et la comparaison de modèles
- La visualisation des résultats

## Structure du Projet

```
Reconnaissance-de-chiffres-manuscrits/
├── Note_book.ipynb          # Notebook Jupyter contenant l'analyse complète
├── mnist_cnn.keras          # Modèle CNN pré-entraîné
├── README.md                # Ce fichier
└── requirements.txt         # Dépendances du projet
```

## Installation

### Prérequis
- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)

### Étapes d'installation

1. Clonez le repository ou téléchargez les fichiers du projet

2. Créez un environnement virtuel (recommandé) :
```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
```

3. Installez les dépendances :
```bash
pip install -r requirements.txt
```

## Utilisation

### Exécuter le notebook complet

```bash
jupyter notebook Note_book.ipynb
```

Le notebook contient :
1. **Importation et chargement des données** - Chargement du dataset MNIST
2. **Analyse exploratoire** - Visualisation de la distribution des classes
3. **Prétraitement des données** - Normalisation et encodage one-hot
4. **Entraînement de modèles classiques** - Régression Logistique, SVM, KNN
5. **Construction d'un CNN** - Réseau de neurones convolutif personnalisé
6. **Évaluation des modèles** - Matrice de confusion, rapport de classification
7. **Visualisation des résultats** - Graphiques de performance et prédictions

## Modèles Implémentés

- **Régression Logistique** - Baseline simple et rapide
- **Support Vector Machine (SVM)** - Classification non-linéaire
- **K-Nearest Neighbors (KNN)** - Approche basée sur la distance
- **CNN (Convolutional Neural Network)** - Deep learning pour haute précision

## Résultats Attendus

Le CNN devrait atteindre une précision supérieure à **98%** sur l'ensemble de test MNIST.

## Dépendances Principales

- **TensorFlow/Keras** - Framework deep learning
- **NumPy** - Calculs numériques
- **Scikit-learn** - Algorithmes de machine learning classique
- **Matplotlib & Seaborn** - Visualisation des données
- **Pandas** - Manipulation de données

Pour la liste complète, consultez `requirements.txt`.

## Exigences du Système

- RAM : 4 GB minimum (8 GB recommandé)
- Stockage : 500 MB
- GPU : Optionnel (accélère l'entraînement du CNN)

## Auteur

Projet de reconnaissance de chiffres manuscrits - 2026

## Licence

Ce projet est fourni à des fins éducatives.
