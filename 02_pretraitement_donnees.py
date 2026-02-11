# ============================================================================
# PHASE 3 : Prétraitement des données 
# ============================================================================
# Ce script applique les techniques suivantes :
# 1. Gestion des valeurs manquantes (imputation)
# 2. Gestion des outliers (valeurs aberrantes)
# 3. Transformation des données (normalisation/standardisation)
# 4. Équilibrage du dataset (sur-échantillonnage)
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print(" PRÉTRAITEMENT COMPLET DES DONNÉES")
print("=" * 80)

# ============================================================================
# 1. CHARGEMENT DU DATASET
# ============================================================================
print("\n📁 Chargement du dataset...")

try:
    df = pd.read_csv('diabetes.csv')
    print("✅ Dataset chargé")
except:
    print("❌ Fichier diabetes.csv introuvable")
    exit()

print(f"📊 Dimensions initiales : {df.shape}")
print(f"📋 Colonnes trouvées : {list(df.columns)}")

# ============================================================================
# DÉTECTION AUTOMATIQUE DES NOMS DE COLONNES
# ============================================================================
print("\n🔍 Détection des noms de colonnes...")

# Mapping des noms possibles pour uniformiser le dataset
column_mapping = {}

# Détecter Pregnancies (nombre de grossesses)
for col in df.columns:
    col_lower = col.lower()
    if 'preg' in col_lower:
        column_mapping['Pregnancies'] = col
        print(f"   ✅ Pregnancies -> {col}")
        break

# Détecter Glucose (taux de glucose)
for col in df.columns:
    col_lower = col.lower()
    if 'glu' in col_lower or 'plas' in col_lower:
        column_mapping['Glucose'] = col
        print(f"   ✅ Glucose -> {col}")
        break

# Détecter BloodPressure (tension artérielle)
for col in df.columns:
    col_lower = col.lower()
    if 'blood' in col_lower or 'pres' in col_lower or 'bp' in col_lower:
        column_mapping['BloodPressure'] = col
        print(f"   ✅ BloodPressure -> {col}")
        break

# Détecter SkinThickness (épaisseur de la peau)
for col in df.columns:
    col_lower = col.lower()
    if 'skin' in col_lower or 'thick' in col_lower:
        column_mapping['SkinThickness'] = col
        print(f"   ✅ SkinThickness -> {col}")
        break

# Détecter Insulin (taux d'insuline)
for col in df.columns:
    col_lower = col.lower()
    if 'insu' in col_lower:
        column_mapping['Insulin'] = col
        print(f"   ✅ Insulin -> {col}")
        break

# Détecter BMI (indice de masse corporelle)
for col in df.columns:
    col_lower = col.lower()
    if 'bmi' in col_lower or 'mass' in col_lower:
        column_mapping['BMI'] = col
        print(f"   ✅ BMI -> {col}")
        break

# Détecter DiabetesPedigreeFunction (facteur héréditaire)
for col in df.columns:
    col_lower = col.lower()
    if 'pedi' in col_lower or 'function' in col_lower or 'dpf' in col_lower:
        column_mapping['DiabetesPedigreeFunction'] = col
        print(f"   ✅ DiabetesPedigreeFunction -> {col}")
        break

# Détecter Age (âge)
for col in df.columns:
    col_lower = col.lower()
    if 'age' in col_lower:
        column_mapping['Age'] = col
        print(f"   ✅ Age -> {col}")
        break

# Détecter Outcome (variable cible : diabétique ou non)
for col in df.columns:
    col_lower = col.lower()
    if 'outcome' in col_lower or 'class' in col_lower or 'target' in col_lower:
        column_mapping['Outcome'] = col
        print(f"   ✅ Outcome -> {col}")
        break

# Vérifier que toutes les colonnes nécessaires sont présentes
required_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

missing_cols = [col for col in required_cols if col not in column_mapping]
if missing_cols:
    print(f"\n⚠️  Colonnes manquantes : {missing_cols}")
    print("💡 Veuillez vérifier le fichier diabetes.csv")
    exit()

# Renommer les colonnes pour avoir des noms standardisés
df_renamed = df.rename(columns={v: k for k, v in column_mapping.items()})
print("\n✅ Colonnes standardisées")

# ============================================================================
# 2. ANALYSE DES VALEURS MANQUANTES (Figure 2.1)
# ============================================================================
# Selon le cours : Les valeurs zéro dans ces variables médicales sont 
# considérées comme des valeurs manquantes car biologiquement impossibles
# ============================================================================
print("\n" + "=" * 80)
print("🔍 ÉTAPE 1/5 : ANALYSE DES VALEURS MANQUANTES")
print("=" * 80)

# Variables qui ne peuvent pas être zéro (valeurs biologiquement impossibles)
zero_vars = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

print("\n⚠️  Valeurs zéro (considérées comme manquantes) :")
for var in zero_vars:
    zero_count = (df_renamed[var] == 0).sum()
    zero_percent = (zero_count / len(df_renamed)) * 100
    print(f"   - {var:20s} : {zero_count:3d} valeurs ({zero_percent:.1f}%)")

# Visualisation des valeurs manquantes (Figure 2.1 du cours)
zero_counts = pd.Series({var: (df_renamed[var] == 0).sum() for var in zero_vars})

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(zero_counts.index, zero_counts.values, color='orange', alpha=0.7, 
              edgecolor='black', linewidth=2)
ax.set_xlabel('Variables', fontsize=12, fontweight='bold')
ax.set_ylabel('Nombre de valeurs nulles (0)', fontsize=12, fontweight='bold')
ax.set_title('Figure 2.1 : Visualisation des valeurs nulles\n(Variables médicales)', 
             fontsize=14, fontweight='bold', pad=20)
ax.tick_params(axis='x', rotation=45)
ax.grid(True, alpha=0.3, axis='y')

# Ajouter les valeurs sur les barres
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('Figure_2.1_Valeurs_nulles.png', dpi=300, bbox_inches='tight')
print("\n✅ Figure 2.1 sauvegardée : Figure_2.1_Valeurs_nulles.png")
plt.show()

# ============================================================================
# 3. GESTION DES VALEURS MANQUANTES - IMPUTATION PAR MOYENNE
# ============================================================================
# Technique du cours : Imputation simple par moyenne
# ============================================================================
print("\n" + "=" * 80)
print("🧹 ÉTAPE 2/5 : GESTION DES VALEURS MANQUANTES (IMPUTATION)")
print("=" * 80)

print("\n📝 Technique utilisée : IMPUTATION SIMPLE PAR MOYENNE")
print("─" * 80)

# Créer une copie pour le nettoyage
df_clean = df_renamed.copy()

# Application de l'imputation par moyenne (comme dans le cours)
for column in zero_vars:
    # Calculer la moyenne en excluant les zéros (valeurs manquantes)
    mean_value = df_clean[df_clean[column] != 0][column].mean()
    
    # Remplacer les zéros par la moyenne
    df_clean[column] = df_clean[column].replace(0, mean_value)
    
    print(f"✅ {column:20s} : Zéros remplacés par moyenne = {mean_value:.2f}")

# Vérification : il ne devrait plus y avoir de zéros
print("\n✅ Vérification après imputation :")
for var in zero_vars:
    zero_count = (df_clean[var] == 0).sum()
    print(f"   - {var:20s} : {zero_count} valeurs nulles restantes")

print("\n📊 Aperçu des données après imputation :")
print(df_clean.head())

# ============================================================================
# 4. GESTION DES OUTLIERS (VALEURS ABERRANTES) - NOUVELLE ÉTAPE
# ============================================================================
# La technique : Détection par IQR (Interquartile Range)
# Les outliers sont des valeurs extrêmes qui peuvent biaiser le modèle
# ============================================================================
print("\n" + "=" * 80)
print("🎯 ÉTAPE 3/5 : GESTION DES OUTLIERS (VALEURS ABERRANTES)")
print("=" * 80)

print("\n📝 Technique utilisée : DÉTECTION PAR IQR (Interquartile Range)")
print("(Section 'Gestion des outliers')")
print("─" * 80)

def detect_outliers_iqr(df, column):
    """
    Détecte les outliers avec la méthode IQR :
    - Q1 = 25ème percentile
    - Q3 = 75ème percentile
    - IQR = Q3 - Q1
    - Outliers : valeurs < Q1 - 1.5*IQR OU valeurs > Q3 + 1.5*IQR
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    return outliers, lower_bound, upper_bound

# Détecter et traiter les outliers pour toutes les variables numériques (sauf Outcome)
print("\n🔍 Détection des outliers :")
outliers_summary = {}

for col in df_clean.select_dtypes(include=[np.number]).columns:
    if col != 'Outcome':  # Ne pas traiter la variable cible
        outliers, lower, upper = detect_outliers_iqr(df_clean, col)
        n_outliers = outliers.sum()
        outliers_summary[col] = n_outliers
        
        print(f"   - {col:25s} : {n_outliers:3d} outliers détectés "
              f"(bornes: [{lower:.2f}, {upper:.2f}])")
        
        # Option choisie : Remplacer les outliers par la médiane (robuste)
        # Comme recommandé dans le cours : "Remplacer les extrêmes par des valeurs max"
        if n_outliers > 0:
            median_value = df_clean[col].median()
            df_clean.loc[outliers, col] = median_value
            print(f"     → Remplacés par la médiane = {median_value:.2f}")

# Visualisation des outliers détectés (Figure supplémentaire)
fig, ax = plt.subplots(figsize=(12, 6))
cols_with_outliers = list(outliers_summary.keys())
outlier_counts = list(outliers_summary.values())

bars = ax.bar(cols_with_outliers, outlier_counts, color='red', alpha=0.7, 
              edgecolor='black', linewidth=2)
ax.set_xlabel('Variables', fontsize=12, fontweight='bold')
ax.set_ylabel('Nombre d\'outliers détectés', fontsize=12, fontweight='bold')
ax.set_title('Figure 2.1bis : Détection des valeurs aberrantes (Outliers)\n'
             'Méthode IQR', 
             fontsize=14, fontweight='bold', pad=20)
ax.tick_params(axis='x', rotation=45)
ax.grid(True, alpha=0.3, axis='y')

# Ajouter les valeurs
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('Figure_2.1bis_Outliers.png', dpi=300, bbox_inches='tight')
print("\n✅ Figure 2.1bis sauvegardée : Figure_2.1bis_Outliers.png")
plt.show()

print(f"\n✅ Total d'outliers traités : {sum(outliers_summary.values())}")

# ============================================================================
# 5. TRANSFORMATION DES DONNÉES - STANDARDISATION
# ============================================================================
# Technique du cours : Standardisation (moyenne=0, écart-type=1)
# Formule : Z = (X - μ) / σ
# Essentiel pour SVM, régression, KNN
# ============================================================================
print("\n" + "=" * 80)
print("📐 ÉTAPE 4/5 : TRANSFORMATION DES DONNÉES (STANDARDISATION)")
print("=" * 80)

print("\n📝 Technique utilisée : STANDARDISATION (Z-score)")
print("   Formule : Z = (X - μ) / σ")
print("   (Conforme au cours - Section 'Standardisation')")
print("   → Moyenne = 0, Écart-type = 1")
print("─" * 80)

# Séparer les features (X) et la target (y)
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

# Statistiques AVANT standardisation
print("\n📊 Statistiques AVANT standardisation :")
print(X.describe().loc[['mean', 'std']].round(2))

# Application de la standardisation avec StandardScaler de sklearn
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convertir en DataFrame pour garder les noms de colonnes
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

print("\n📊 Statistiques APRÈS standardisation :")
print(X_scaled_df.describe().loc[['mean', 'std']].round(2))
print("\n✅ Toutes les variables ont maintenant une moyenne ≈ 0 et un écart-type ≈ 1")

# Visualisation : Comparaison avant/après standardisation
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Figure 2.3 : Effet de la standardisation sur les variables\n'
             'Avant (bleu) vs Après (orange)', 
             fontsize=14, fontweight='bold')

for idx, col in enumerate(X.columns):
    row = idx // 4
    col_idx = idx % 4
    ax = axes[row, col_idx]
    
    # Avant standardisation
    ax.hist(X[col], bins=30, alpha=0.5, label='Avant', color='blue', edgecolor='black')
    # Après standardisation
    ax.hist(X_scaled_df[col], bins=30, alpha=0.5, label='Après', color='orange', edgecolor='black')
    
    ax.set_title(col, fontsize=10, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('Figure_2.3_Standardisation.png', dpi=300, bbox_inches='tight')
print("\n✅ Figure 2.3 sauvegardée : Figure_2.3_Standardisation.png")
plt.show()

# Recombiner X_scaled avec y pour avoir le dataset complet
df_scaled = pd.concat([X_scaled_df, y.reset_index(drop=True)], axis=1)

# ============================================================================
# OPTION ALTERNATIVE : NORMALISATION (si on préfére des valeurs entre 0 et 1)
# ============================================================================

"""
print("\n" + "─" * 80)
print("📝 ALTERNATIVE : NORMALISATION (Min-Max Scaling)")
print("   Formule : X_norm = (X - X_min) / (X_max - X_min)")
print("   → Valeurs entre 0 et 1")
print("─" * 80)

# Normalisation avec MinMaxScaler
normalizer = MinMaxScaler()
X_normalized = normalizer.fit_transform(X)
X_normalized_df = pd.DataFrame(X_normalized, columns=X.columns)

print("\n📊 Statistiques APRÈS normalisation :")
print(X_normalized_df.describe().loc[['min', 'max']].round(2))
print("\n✅ Toutes les variables sont maintenant entre 0 et 1")

# Recombiner avec y
df_normalized = pd.concat([X_normalized_df, y.reset_index(drop=True)], axis=1)
"""

# ============================================================================
# 6. ÉQUILIBRAGE DU DATASET - SUR-ÉCHANTILLONNAGE
# ============================================================================
# Technique du cours : OverSampling (Sur-échantillonnage)
# Augmenter la classe minoritaire pour équilibrer les données
# ============================================================================
print("\n" + "=" * 80)
print("⚖️  ÉTAPE 5/5 : ÉQUILIBRAGE DU DATASET (SUR-ÉCHANTILLONNAGE)")
print("=" * 80)

print("\n📝 Technique utilisée : SUR-ÉCHANTILLONNAGE (OverSampling)")
print("   (Conforme au cours - Section 'Sur-échantillonnage')")
print("   → Augmenter la classe minoritaire par réplication")
print("─" * 80)

# Utiliser le dataset standardisé (df_scaled)
print("\n📊 Distribution AVANT équilibrage :")
outcome_before = df_scaled['Outcome'].value_counts()
print(outcome_before)

# Conversion en numérique si nécessaire
if df_scaled['Outcome'].dtype == 'object' or df_scaled['Outcome'].dtype.name == 'category':
    print("\n⚠️  Conversion de la variable Outcome en numérique...")
    outcome_map = {}
    for val in df_scaled['Outcome'].unique():
        if 'neg' in str(val).lower() or str(val) == '0':
            outcome_map[val] = 0
        else:
            outcome_map[val] = 1
    df_scaled['Outcome'] = df_scaled['Outcome'].map(outcome_map)
    print("✅ Conversion effectuée")

# Séparer les deux classes
df_majority = df_scaled[df_scaled['Outcome'] == 0]  # Classe majoritaire (non-diabétique)
df_minority = df_scaled[df_scaled['Outcome'] == 1]  # Classe minoritaire (diabétique)

print(f"\n   - Classe majoritaire (0) : {len(df_majority)} échantillons")
print(f"   - Classe minoritaire (1) : {len(df_minority)} échantillons")

# Sur-échantillonner la classe minoritaire avec resample de sklearn
# On réplique aléatoirement des échantillons de la classe minoritaire
df_minority_upsampled = resample(df_minority,
                                 replace=True,  # Avec remplacement (permet les doublons)
                                 n_samples=len(df_majority),  # Même taille que la majorité
                                 random_state=42)  # Pour la reproductibilité

# Combiner les deux classes
df_balanced = pd.concat([df_majority, df_minority_upsampled])

# Mélanger le dataset pour éviter que toutes les classes soient groupées
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print("\n📊 Distribution APRÈS équilibrage :")
outcome_after = df_balanced['Outcome'].value_counts()
print(outcome_after)
print("\n✅ Les classes sont maintenant parfaitement équilibrées (50/50)")

# Visualisation de l'équilibrage (Figure 2.2)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Avant équilibrage
outcome_counts_before = df_scaled['Outcome'].value_counts().sort_index()
colors = ['green', 'red']
bars1 = axes[0].bar(outcome_counts_before.index, outcome_counts_before.values, 
                    color=colors, alpha=0.7, edgecolor='black', linewidth=2)
axes[0].set_title('Avant équilibrage', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Outcome', fontsize=11)
axes[0].set_ylabel('Count', fontsize=11)
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(['Non-Diabétique (0)', 'Diabétique (1)'])
axes[0].grid(True, alpha=0.3, axis='y')

for i, (idx, v) in enumerate(outcome_counts_before.items()):
    axes[0].text(i, v + 10, str(v), ha='center', va='bottom', 
                fontweight='bold', fontsize=11)

# Après équilibrage
outcome_counts_after = df_balanced['Outcome'].value_counts().sort_index()
bars2 = axes[1].bar(outcome_counts_after.index, outcome_counts_after.values, 
                    color=colors, alpha=0.7, edgecolor='black', linewidth=2)
axes[1].set_title('Après équilibrage (Sur-échantillonnage)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Outcome', fontsize=11)
axes[1].set_ylabel('Count', fontsize=11)
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['Non-Diabétique (0)', 'Diabétique (1)'])
axes[1].grid(True, alpha=0.3, axis='y')

for i, (idx, v) in enumerate(outcome_counts_after.items()):
    axes[1].text(i, v + 10, str(v), ha='center', va='bottom', 
                fontweight='bold', fontsize=11)

fig.suptitle('Figure 2.2 : Répartition des données après équilibrage du dataset', 
             fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('Figure_2.2_Equilibrage_dataset.png', dpi=300, bbox_inches='tight')
print("\n✅ Figure 2.2 sauvegardée : Figure_2.2_Equilibrage_dataset.png")
plt.show()

# ============================================================================
# 7. SAUVEGARDE DES DONNÉES PRÉTRAITÉES
# ============================================================================
print("\n" + "=" * 80)
print("💾 SAUVEGARDE DES DONNÉES PRÉTRAITÉES")
print("=" * 80)

# S'assurer que les colonnes sont dans le bon ordre
final_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df_balanced = df_balanced[final_columns]

# Sauvegarder le dataset complètement prétraité
df_balanced.to_csv('diabetes_preprocessed.csv', index=False)
print("✅ Données prétraitées sauvegardées : diabetes_preprocessed.csv")

# Sauvegarder aussi le scaler pour l'utiliser lors de la prédiction
import joblib
joblib.dump(scaler, 'scaler.pkl')
print("✅ Scaler sauvegardé : scaler.pkl")
print("   (Nécessaire pour standardiser les nouvelles données lors de la prédiction)")

# ============================================================================
# 8. RÉSUMÉ FINAL
# ============================================================================
print("\n" + "=" * 80)
print("📊 RÉSUMÉ DU PRÉTRAITEMENT COMPLET")
print("=" * 80)

print(f"\n📈 Évolution du dataset :")
print(f"   1. Dataset initial          : {df.shape}")
print(f"   2. Après nettoyage          : {df_clean.shape}")
print(f"   3. Après traitement outliers: {df_clean.shape}")
print(f"   4. Après standardisation    : {df_scaled.shape}")
print(f"   5. Après équilibrage        : {df_balanced.shape}")

print("\n✅ TOUTES LES TECHNIQUES DU COURS ONT ÉTÉ APPLIQUÉES :")
print("   ✓ Gestion des valeurs manquantes (imputation par moyenne)")
print("   ✓ Gestion des outliers (détection IQR + remplacement par médiane)")
print("   ✓ Transformation des données (standardisation Z-score)")
print("   ✓ Équilibrage du dataset (sur-échantillonnage)")

print("\n📊 Statistiques finales du dataset prétraité :")
print(df_balanced.describe())

print("\n" + "=" * 80)
print("🎉 PRÉTRAITEMENT TERMINÉ AVEC SUCCÈS !")
print("=" * 80)
print("📁 Fichiers générés :")
print("   - Figure_2.1_Valeurs_nulles.png")
print("   - Figure_2.1bis_Outliers.png")
print("   - Figure_2.3_Standardisation.png")
print("   - Figure_2.2_Equilibrage_dataset.png")
print("   - diabetes_preprocessed.csv (données prêtes pour l'entraînement)")
print("   - scaler.pkl (pour standardiser de nouvelles données)")
print("\non passe à l'entraînement des modèles !")
print("=" * 80)