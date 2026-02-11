# ============================================================================
# PHASE 3 : Entraînement et évaluation
# ============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def calculate_metrics(y_true, y_pred, y_proba):
    """Calcule toutes les métriques d'évaluation"""
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_true, y_proba)
    }
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['Specificite'] = specificity
    
    return metrics

def explain_best_metrics():
    """Explique les métriques importantes"""
    print("\n" + "=" * 80)
    print("📚 MÉTRIQUES IMPORTANTES POUR LE DIABÈTE")
    print("=" * 80)
    
    print("""
🔹 RECALL (Sensibilité) -  LA PLUS IMPORTANTE
   → Parmi les VRAIS diabétiques, combien sont détectés ?
   → Objectif : > 80% (ne pas manquer de malades !)
   → Formule : TP / (TP + FN)

🔹 F1-SCORE - 
   → Équilibre entre Precision et Recall
   → Objectif : > 0.75
   → Bon indicateur global de performance

🔹 ROC-AUC - 
   → Capacité du modèle à discriminer diabétiques/non-diabétiques
   → Objectif : > 0.85 (0.5 = hasard, 1.0 = parfait)

⚠️ POURQUOI RECALL EST PRIORITAIRE ?
   • Faux Négatif (FN) = Diabétique manqué → DANGER !
   • Faux Positif (FP) = Fausse alerte → Stress mais pas mortel
    """)

def train_and_evaluate():
    """Pipeline optimisée avec graphiques corrigés"""
    
    print("=" * 80)
    print("🥼 ÉVALUATION AVEC VALIDATION CROISÉE - PRÉDICTION DU DIABÈTE")
    print("=" * 80)
    
    # =========================================================================
    # 1. CHARGEMENT DES DONNÉES DÉJÀ STANDARDISÉES
    # =========================================================================
    try:
        data = pd.read_csv('diabetes_preprocessed.csv')
        print("\n✅ Données chargées : diabetes_preprocessed.csv")
        print("   ℹ️ Ces données sont DÉJÀ standardisées dans le prétraitement")
    except FileNotFoundError:
        print("\n❌ Fichier diabetes_preprocessed.csv introuvable")
        print("💡 Lancez : python 03_pretraitement_donnees.py")
        return
    
    X = data.drop('Outcome', axis=1)
    y = data['Outcome']
    
    print(f"📊 Dataset : {X.shape[0]} patients, {X.shape[1]} caractéristiques")
    print(f"   - Diabétiques : {sum(y == 1)}")
    print(f"   - Non-diabétiques : {sum(y == 0)}")
    
    # =========================================================================
    # 2. DIVISION DES DONNÉES (SANS RE-STANDARDISATION!)
    # =========================================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📂 Division des données :")
    print(f"   - Entraînement : {X_train.shape[0]} patients (80%)")
    print(f"   - Test : {X_test.shape[0]} patients (20%)")
    print(f"✅ Les données sont déjà standardisées")
    
    # =========================================================================
    # 3. MODÈLES
    # =========================================================================
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),#Modèle linéaire qui calcule la probabilité d’être diabétique à l’aide d’une équation mathématique.
        'KNN': KNeighborsClassifier(n_neighbors=5),#Modèle basé sur la distance qui classe un patient selon la majorité de ses voisins les plus proches.
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),#Modèle qui cherche la frontière optimale séparant diabétiques et non-diabétiques avec la marge maximale.
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),#Ensemble de plusieurs arbres de décision dont le vote collectif permet d’obtenir une prédiction plus stable et précise
        'Decision Tree': DecisionTreeClassifier(random_state=42)#Modèle en forme d’arbre qui prend des décisions à partir de règles simples du type “SI condition ALORS classe”.
    }
    
    # =========================================================================
    # 4. ENTRAÎNEMENT CLASSIQUE (SPLIT SIMPLE)
    # =========================================================================
    print("\n" + "=" * 80)
    print("🚀 PHASE 1 : ENTRAÎNEMENT AVEC SPLIT SIMPLE (80/20)")
    print("=" * 80)
    
    results_split = pd.DataFrame()
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n📊 {name}...", end=" ")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = calculate_metrics(y_test, y_pred, y_proba)
        metrics['Modele'] = name
        
        results_split = pd.concat([results_split, pd.DataFrame([metrics])], ignore_index=True)
        trained_models[name] = model
        print("✅")
    
    cols = ['Modele', 'Recall', 'F1-Score', 'ROC-AUC', 'Precision', 'Accuracy', 'Specificite']
    results_split = results_split[cols]
    
    print("\n" + "=" * 80)
    print("📊 RÉSULTATS - SPLIT SIMPLE")
    print("=" * 80)
    print("\n" + results_split.to_string(index=False))
    
    # =========================================================================
    # 5. VALIDATION CROISÉE (K-FOLD)
    # =========================================================================
    print("\n" + "=" * 80)
    print("🔄 PHASE 2 : VALIDATION CROISÉE K-FOLD")
    print("=" * 80)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    cv_results = {}
    results_cv = pd.DataFrame()
    
    for name, model in models.items():
        print(f"\n🔄 {name}...")
        
        recall_scores = cross_val_score(model, X_train, y_train, 
                                       cv=cv, scoring='recall')
        f1_scores = cross_val_score(model, X_train, y_train, 
                                   cv=cv, scoring='f1')
        roc_scores = cross_val_score(model, X_train, y_train, 
                                    cv=cv, scoring='roc_auc')
        
        cv_results[name] = {
            'recall_mean': recall_scores.mean(),
            'recall_std': recall_scores.std(),
            'f1_mean': f1_scores.mean(),
            'f1_std': f1_scores.std(),
            'roc_mean': roc_scores.mean(),
            'roc_std': roc_scores.std()
        }
        
        results_cv = pd.concat([results_cv, pd.DataFrame([{
            'Modele': name,
            'Recall (CV)': f"{recall_scores.mean():.3f} ± {recall_scores.std():.3f}",
            'F1-Score (CV)': f"{f1_scores.mean():.3f} ± {f1_scores.std():.3f}",
            'ROC-AUC (CV)': f"{roc_scores.mean():.3f} ± {roc_scores.std():.3f}"
        }])], ignore_index=True)
        
        print(f"   ✅ Recall : {recall_scores.mean():.3f} (± {recall_scores.std():.3f})")
    
    print("\n" + "=" * 80)
    print("📊 RÉSULTATS - VALIDATION CROISÉE (5-FOLD)")
    print("=" * 80)
    print("\n" + results_cv.to_string(index=False))
    
    # =========================================================================
    # 6. SÉLECTION DU MEILLEUR MODÈLE
    # =========================================================================
    explain_best_metrics()
    
    best_cv_name = max(cv_results.items(), key=lambda x: x[1]['recall_mean'])[0]
    best_model = trained_models[best_cv_name]
    
    print("\n" + "=" * 80)
    print("🏆 MEILLEUR MODÈLE SÉLECTIONNÉ")
    print("=" * 80)
    print(f"\n✅ MODÈLE FINAL RETENU : {best_cv_name}")
    print(f"   • Recall : {cv_results[best_cv_name]['recall_mean']:.3f} ± {cv_results[best_cv_name]['recall_std']:.3f}")
    
    # =========================================================================
    # 7. GRAPHIQUE 1 : COMPARAISON COMPLÈTE DES MODÈLES 
    # =========================================================================
    print("\n" + "=" * 80)
    print("📈 GÉNÉRATION DES GRAPHIQUES")
    print("=" * 80)
    
    # Toutes les métriques à afficher
    metrics_to_plot = ['Recall', 'Precision', 'F1-Score', 'Accuracy', 'ROC-AUC', 'Specificite']
    n_metrics = len(metrics_to_plot)
    
    fig1, ax = plt.subplots(figsize=(16, 8))
    
    x = np.arange(len(models))
    bar_width = 0.14  # Largeur ajustée pour 6 métriques
    
    # Palette de couleurs distinctes
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    
    # Dessiner les barres pour chaque métrique
    for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
        values = results_split[metric].values
        offset = (i - n_metrics/2) * bar_width + bar_width/2
        bars = ax.bar(x + offset, values, bar_width, label=metric, 
                     color=color, alpha=0.85, edgecolor='black', linewidth=1.2)
        
        # Ajouter les valeurs au-dessus des barres (seulement pour les 3 plus importantes)
        if metric in ['Recall', 'F1-Score', 'ROC-AUC']:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Ligne de seuil
    ax.axhline(y=0.80, color='red', linestyle='--', linewidth=2, 
               alpha=0.4, label='Seuil recommandé (0.80)')
    
    ax.set_xlabel('Modèles', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('COMPARAISON COMPLÈTE DES MODÈLES - Toutes les Métriques\n(Recall = Métrique Prioritaire pour le Diabète)', 
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(results_split['Modele'], fontsize=10, fontweight='bold', rotation=15, ha='right')
    ax.legend(fontsize=10, loc='lower right', ncol=2)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_ylim(0, 1.05)
    
    # Mettre en évidence le meilleur modèle (sur Recall)
    best_idx = results_split['Recall'].idxmax()
    rect = plt.Rectangle((x[best_idx] - 0.45, 0), 0.9, 1.05, 
                         fill=False, edgecolor='gold', linewidth=4, linestyle='--', alpha=0.7)
    ax.add_patch(rect)
    
    plt.tight_layout()
    plt.savefig('Graphique_1_Comparaison_Complete_Modeles.png', dpi=300, bbox_inches='tight')
    print("✅ Graphique 1 sauvegardé : Graphique_1_Comparaison_Complete_Modeles.png")
    plt.show()
    
    # =========================================================================
    # 8. GRAPHIQUE 2 : FOCUS SUR LES 3 MÉTRIQUES PRINCIPALES
    # =========================================================================
    fig2, ax = plt.subplots(figsize=(14, 7))
    
    priority_metrics = ['Recall', 'F1-Score', 'ROC-AUC']
    priority_colors = ['#e74c3c', '#2ecc71', '#3498db']
    
    x = np.arange(len(models))
    bar_width = 0.25
    
    for i, (metric, color) in enumerate(zip(priority_metrics, priority_colors)):
        values = results_split[metric].values
        bars = ax.bar(x + i*bar_width, values, bar_width, label=metric, 
                     color=color, alpha=0.85, edgecolor='black', linewidth=1.5)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.axhline(y=0.80, color='red', linestyle='--', linewidth=2, 
               alpha=0.4, label='Seuil recommandé (0.80)')
    
    ax.set_xlabel('Modèles', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('FOCUS : 3 Métriques Médicales Prioritaires\n(Optimisation pour la détection du diabète)', 
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x + bar_width)
    ax.set_xticklabels(results_split['Modele'], fontsize=11, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig('Graphique_2_Focus_Metriques_Prioritaires.png', dpi=300, bbox_inches='tight')
    print("✅ Graphique 2 sauvegardé : Graphique_2_Focus_Metriques_Prioritaires.png")
    plt.show()
    
    # =========================================================================
    # 9. GRAPHIQUE 3 : MATRICE DE CONFUSION
    # =========================================================================
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    
    fig3, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn_r', ax=ax,
                cbar_kws={'label': 'Nombre de patients'},
                annot_kws={'size': 20, 'weight': 'bold'},
                linewidths=2, linecolor='black')
    
    ax.set_title(f'MATRICE DE CONFUSION - {best_cv_name}\n(Meilleur modèle selon Cross-Validation)', 
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_ylabel('Réalité (Vraie classe)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Prédiction du modèle', fontsize=13, fontweight='bold')
    ax.set_xticklabels(['Non-Diabète', 'Diabète'], fontsize=12, fontweight='bold')
    ax.set_yticklabels(['Non-Diabète', 'Diabète'], fontsize=12, fontweight='bold', rotation=0)
    
    tn, fp, fn, tp = cm.ravel()
    
    plt.tight_layout()
    plt.savefig('Graphique_3_Matrice_Confusion.png', dpi=300, bbox_inches='tight')
    print("✅ Graphique 3 sauvegardé : Graphique_3_Matrice_Confusion.png")
    plt.show()
    
    # =========================================================================
    # 10. SAUVEGARDE DES MODÈLES
    # =========================================================================
    joblib.dump(best_model, 'model.pkl')
    results_split.to_csv('resultats_split.csv', index=False)
    results_cv.to_csv('resultats_cross_validation.csv', index=False)
    
    print("\n" + "=" * 80)
    print("💾 SAUVEGARDE")
    print("=" * 80)
    print(f"✅ Modèle sauvegardé : model.pkl ({best_cv_name})")
    print(f"✅ Résultats Split : resultats_split.csv")
    print(f"✅ Résultats CV : resultats_cross_validation.csv")
    
    print("\n" + "=" * 80)
    print("🎉 ÉVALUATION TERMINÉE !")
    print("=" * 80)
    print("\n📊 Fichiers générés :")
    print("   1. Graphique_1_Comparaison_Complete_Modeles.png (TOUTES les métriques)")
    print("   2. Graphique_2_Focus_Metriques_Prioritaires.png (3 métriques clés)")
    print("   3. Graphique_3_Matrice_Confusion.png")
    print("\n Tester l'interface : python 04_interface_systeme.py")

if __name__ == "__main__":
    train_and_evaluate()