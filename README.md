# Répartition intelligente de l'aide alimentaire - AI for Good

Projet éducatif de machine learning avec **données imaginées** pour aider une organisation humanitaire à mieux répartir l'aide alimentaire entre plusieurs quartiers.

L'objectif est de prédire les besoins alimentaires d'une zone, puis de proposer une allocation équitable des paniers disponibles selon la vulnérabilité, la population, les ruptures de stock et l'urgence.

> ⚠️ Projet pédagogique. Les données sont fictives et ne doivent pas être utilisées pour prendre de vraies décisions humanitaires sans validation terrain.

## Fonctionnalités

- Génération d'un dataset fictif de quartiers.
- Prédiction des besoins en paniers alimentaires.
- Score de priorité humanitaire.
- Allocation intelligente avec contrainte de stock limité.
- Visualisations simples.
- Notebook compatible Google Colab.
- Code prêt pour GitHub.

## Structure

```text
food_aid_allocation_project/
├── data/
│   └── imaginary_food_aid_data.csv
├── models/
│   └── food_need_model.joblib
├── notebooks/
│   └── Food_Aid_Allocation_Colab.ipynb
├── outputs/
│   ├── allocation_results.csv
│   └── priority_chart.png
├── src/
│   ├── generate_data.py
│   ├── train_model.py
│   ├── allocate_food.py
│   └── visualize.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation locale

```bash
git clone https://github.com/TON-NOM/food-aid-allocation-project.git
cd food-aid-allocation-project
pip install -r requirements.txt
```

## Exécution complète

```bash
python src/generate_data.py
python src/train_model.py
python src/allocate_food.py
python src/visualize.py
```

## Utilisation sur Google Colab

1. Ouvre `notebooks/Food_Aid_Allocation_Colab.ipynb`.
2. Exécute les cellules dans l'ordre.
3. Le notebook génère les données, entraîne le modèle et crée un fichier de résultats.

## Variables du dataset fictif

| Colonne | Description |
|---|---|
| district | Nom fictif du quartier |
| population | Population estimée |
| poverty_rate | Taux de pauvreté fictif |
| children_rate | Proportion d'enfants |
| elderly_rate | Proportion de personnes âgées |
| unemployment_rate | Taux de chômage |
| recent_disaster_score | Score d'impact d'une catastrophe récente |
| current_food_stock | Stock alimentaire local disponible |
| distance_to_warehouse_km | Distance de l'entrepôt |
| predicted_need_baskets | Besoin réel fictif à apprendre |

## Méthode ML

Le modèle utilise une **Random Forest Regressor** pour prédire le nombre de paniers nécessaires.

Ensuite, l'allocation combine :

- besoin prédit,
- pauvreté,
- vulnérabilité des enfants et personnes âgées,
- impact récent de catastrophe,
- faiblesse du stock local,
- distance logistique.

## Améliorations possibles

- Ajouter une carte avec Folium.
- Ajouter des données réelles ouvertes.
- Ajouter des contraintes de livraison par camion.
- Ajouter une interface Streamlit ou Gradio.
- Ajouter un modèle d'optimisation linéaire.

## Licence

MIT — libre d'utilisation pour apprentissage, portfolio et projets AI for Good.
