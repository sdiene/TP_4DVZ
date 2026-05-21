import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def main():
    print("--- Étape 3 : Analyses de Base & Graphiques ---")
    df = pd.read_csv("data_processed.csv")
    
    # --- ANALYSE 1 : Top 20 des mots les plus fréquents ---
    print("1. Analyse de la fréquence des mots...")
    tous_les_mots = " ".join(df['tokens_lemmatized'].dropna()).split()
    compteur_mots = Counter(tous_les_mots)
    top_mots = compteur_mots.most_common(20)
    
    # Création du graphique 1
    df_mots = pd.DataFrame(top_mots, columns=['Mot', 'Fréquence'])
    plt.figure()
    sns.barplot(data=df_mots, x='Fréquence', y='Mot', palette='viridis', hue='Mot', legend=False)
    plt.title("Top 20 des mots les plus fréquents (Discours d'investiture)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("visuel_top_mots.png", dpi=300)
    plt.close()
    
    # --- ANALYSE 2 : Évolution de la longueur des discours ---
    print("2. Analyse de la longueur des discours à travers le temps...")
    # Compter le nombre de mots du texte d'origine pour avoir la vraie longueur historique
    df['longueur_discours'] = df['text_clean'].apply(lambda x: len(str(x).split()))
    
    # Création du graphique 2
    plt.figure()
    sns.lineplot(data=df, x='Year', y='longueur_discours', marker='o', color='b', linewidth=2)
    plt.title("Évolution de la longueur des discours d'investiture (1789 - Présent)", fontsize=14, fontweight='bold')
    plt.xlabel("Année")
    plt.ylabel("Nombre de mots")
    plt.tight_layout()
    plt.savefig("visuel_evolution_longueur.png", dpi=300)
    plt.close()

    # ANALYSE 3 : Les entités nommées les plus citées
    print("3. Analyse des entités nommées...")
    toutes_les_entites = " ".join(df['entities_extracted'].dropna()).split()
    # Nettoyage rapide pour éviter des micro-résidus de lettres
    compteur_entites = Counter([e for e in toutes_les_entites if len(e) > 2])
    top_entites = compteur_entites.most_common(15)
    
    # Création du graphique 3
    df_entites = pd.DataFrame(top_entites, columns=['Entité', 'Occurrences'])
    plt.figure()
    sns.barplot(data=df_entites, x='Occurrences', y='Entité', palette='magma', hue='Entité', legend=False)
    plt.title("Top 15 des entités nommées les plus citées (Lieux, Personnes, Pays)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("visuel_top_entites.png", dpi=300)
    plt.close()

    print("Étape 3 terminée avec succès ! 3 graphiques ont été générés.")

if __name__ == "__main__":
    main()