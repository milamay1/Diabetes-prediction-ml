# ============================================================================
# PHASE 1 : Exploration et Visualisation des données PIMA
# ============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import urllib.request

warnings.filterwarnings('ignore')

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("EXPLORATION ET VISUALISATION DES DONNÉES PIMA")
print("=" * 80)

# ============================================================================
# 1. CHARGEMENT DU DATASET (avec vérification et téléchargement automatique)
# ============================================================================
print("\n🔍 Vérification du fichier diabetes.csv...")

if os.path.exists('diabetes.csv'):
    print("✅ Le fichier diabetes.csv existe déjà")
    
    # Charger et vérifier
    df = pd.read_csv('diabetes.csv')
    print(f"📊 Dimensions : {df.shape}")
    print(f"📋 Colonnes : {list(df.columns)}")
    
    # Vérifier les colonnes requises
    required_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                       'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    
    if all(col in df.columns for col in required_columns):
        print("✅ Le dataset est correct et prêt à l'emploi !")
    else:
        print("\n⚠️  Attention : Certaines colonnes sont manquantes")
        print(f"   Colonnes attendues : {required_columns}")
        print(f"   Colonnes trouvées : {list(df.columns)}")
        exit()
else:
    print("❌ Le fichier diabetes.csv n'existe pas")
    print("📥 Tentative de téléchargement depuis GitHub...")
    
    try:
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        
        # Télécharger
        urllib.request.urlretrieve(url, 'diabetes_temp.csv')
        
        # Charger avec les noms de colonnes
        column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                       'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
        
        df = pd.read_csv('diabetes_temp.csv', names=column_names)
        
        # Sauvegarder avec les bons noms
        df.to_csv('diabetes.csv', index=False)
        
        # Supprimer le fichier temporaire
        os.remove('diabetes_temp.csv')
        
        print("✅ Dataset téléchargé avec succès !")
        print(f"📊 Dimensions : {df.shape}")
        print(f"📋 Colonnes : {list(df.columns)}")
        
    except Exception as e:
        print(f"❌ Erreur de téléchargement : {e}")
        print("\n💡 Solution manuelle :")
        print("   1. Téléchargez le dataset depuis Kaggle :")
        print("      https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database")
        print("   2. Placez le fichier 'diabetes.csv' dans ce dossier")
        print("   3. Relancez ce script")
        exit()

# ============================================================================
# 2. APERÇU DU DATASET
# ============================================================================
print("\n" + "=" * 80)
print("📋 DESCRIPTION DU DATASET")
print("=" * 80)
print(f"\n📌 Dimensions du dataset : {df.shape}")
print(f"   - Nombre de patients : {df.shape[0]}")
print(f"   - Nombre de caractéristiques : {df.shape[1]}")

print("\n🔍 Premières lignes :")
print(df.head())

print("\n📋 Informations sur les colonnes :")
print(df.info())

print("\n📈 Statistiques descriptives :")
print(df.describe())

# ============================================================================
# 3. RÉPARTITION DES DONNÉES (Figure 1.1)
# ============================================================================
print("\n" + "=" * 80)
print("📊 RÉPARTITION DES CLASSES")
print("=" * 80)

outcome_counts = df['Outcome'].value_counts()
print(f"✅ Non-diabétiques (0) : {outcome_counts[0]} patients")
print(f"⚠️  Diabétiques (1) : {outcome_counts[1]} patients")
print(f"📊 Pourcentage de diabétiques : {(outcome_counts[1]/len(df))*100:.2f}%")

# Visualisation (Figure 1.1)
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['green', 'red']
bars = ax.bar(outcome_counts.index, outcome_counts.values, color=colors, width=0.6)

ax.set_xlabel('Outcome (0 = Non-diabétique, 1 = Diabétique)', 
              fontsize=12, fontweight='bold')
ax.set_ylabel('Count', fontsize=12, fontweight='bold')
ax.set_title('Figure 1.1 : Répartition des données\n(Dataset PIMA)', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks([0, 1])
ax.set_xticklabels(['Non-Diabétique (0)', 'Diabétique (1)'])

# Ajouter les valeurs
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('Figure_1.1_Repartition_donnees.png', dpi=300, bbox_inches='tight')
print("\n✅ Figure 1.1 sauvegardée : Figure_1.1_Repartition_donnees.png")
plt.show()

# ============================================================================
# 4. DISTRIBUTION DES VARIABLES (Figure 1.2)
# ============================================================================
print("\n" + "=" * 80)
print("📊 DISTRIBUTION DES VARIABLES")
print("=" * 80)

variables = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
             'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle('Figure 1.2 : Distribution des Variables\n(Dataset PIMA)', 
             fontsize=16, fontweight='bold', y=0.995)

for idx, var in enumerate(variables):
    row = idx // 3
    col = idx % 3
    ax = axes[row, col]
    
    # Histogramme
    ax.hist(df[var], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_xlabel(var, fontsize=11, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=10)
    ax.set_title(f'{var}', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Statistiques
    mean_val = df[var].mean()
    median_val = df[var].median()
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
               label=f'Moyenne: {mean_val:.2f}')
    ax.axvline(median_val, color='green', linestyle='--', linewidth=2, 
               label=f'Médiane: {median_val:.2f}')
    ax.legend(fontsize=8, loc='upper right')

plt.tight_layout()
plt.savefig('Figure_1.2_Distribution_variables.png', dpi=300, bbox_inches='tight')
print("✅ Figure 1.2 sauvegardée : Figure_1.2_Distribution_variables.png")
plt.show()

# ============================================================================
# 5. MATRICE DE CORRÉLATION (Figure 1.3)
# ============================================================================
print("\n" + "=" * 80)
print("📊 ANALYSE DE CORRÉLATION")
print("=" * 80)

correlation_matrix = df.corr()
print("\n📈 Matrice de corrélation :")
print(correlation_matrix)

print("\n🔍 Corrélations avec le diabète (Outcome) :")
outcome_corr = correlation_matrix['Outcome'].sort_values(ascending=False)
for var, corr in outcome_corr.items():
    if var != 'Outcome':
        print(f"   - {var:30s} : {corr:+.3f}")

# Visualisation (Figure 1.3)
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, center=0)
plt.title('Figure 1.3 : Matrice de Corrélation\n(Dataset PIMA)', 
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('Figure_1.3_Matrice_correlation.png', dpi=300, bbox_inches='tight')
print("\n✅ Figure 1.3 sauvegardée : Figure_1.3_Matrice_correlation.png")
plt.show()

print("\n" + "=" * 80)
print("✅ EXPLORATION TERMINÉE !")
print("=" * 80)
print("📁 Fichiers générés :")
print("   - Figure_1.1_Repartition_donnees.png")
print("   - Figure_1.2_Distribution_variables.png")
print("   - Figure_1.3_Matrice_correlation.png")
print("\n Passer maintenant à l'étape de prétraitement !")