import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud

sns.set_theme(style="whitegrid")

def main():
    print("--- Étape 5 : Analyse TF-IDF & Nuages de Mots ---")
    df = pd.read_csv("data_processed.csv")
    
    df['tokens_lemmatized'] = df['tokens_lemmatized'].fillna("")
    
    #1. CRÉATION DU NUAGE DE MOTS GLOBAL ---
    print("Génération du Nuage de Mots Global...")
    texte_global = " ".join(df['tokens_lemmatized'])
    
    #Création du WordCloud
    wordcloud = WordCloud(width=800, height=400, background_color='white', 
                          colormap='viridis', max_words=100).generate(texte_global)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title("Nuage des mots les plus fréquents (Global)", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig("visuel_wordcloud_global.png", dpi=300)
    plt.close()

    #2. CALCUL DU TF-IDF ---
    print("Calcul des matrices TF-IDF...")
    # Le Vectorizer va calculer l'importance de chaque mot par rapport à chaque discours
    tfidf = TfidfVectorizer(max_features=500)
    tfidf_matrix = tfidf.fit_transform(df['tokens_lemmatized'])
    noms_mots = tfidf.get_feature_names_out()
    
    #3. GRAPHIQUE EN BARRES EN OPPOSITION (Ex: Washington vs Trump) ---
    print("Génération du graphique TF-IDF en opposition...")
    scores_washington = tfidf_matrix[0].toarray()[0]
    scores_trump = tfidf_matrix[len(df)-1].toarray()[0]
    top_indices_wash = np.argsort(scores_washington)[-7:]
    top_indices_trump = np.argsort(scores_trump)[-7:]
    donnees_opposition = []
    
    for idx in top_indices_wash:
        donnees_opposition.append({'Mot': noms_mots[idx], 'TF-IDF': scores_washington[idx], 'Président': 'George Washington (1789)'})
    for idx in top_indices_trump:
        donnees_opposition.append({'Mot': noms_mots[idx], 'TF-IDF': -scores_trump[idx], 'Président': 'Donald Trump (2017)'})
        
    df_opp = pd.DataFrame(donnees_opposition)
    df_opp = df_opp.sort_values(by='TF-IDF')
    plt.figure(figsize=(12, 7))
    colors = ['red' if x < 0 else 'blue' for x in df_opp['TF-IDF']]
    
    sns.barplot(data=df_opp, x='TF-IDF', y='Mot', palette=colors, hue='Mot', legend=False)
    plt.axvline(0, color='black', linewidth=1.5, linestyle='-')
    plt.title("Analyse TF-IDF en opposition : Mots les plus spécifiques", fontsize=14, fontweight='bold')
    plt.xlabel("<--- Donald Trump (Spécificité)  |  George Washington (Spécificité) --->")
    plt.tight_layout()
    
    plt.savefig("visuel_tfidf_opposition.png", dpi=300)
    plt.close()
    
    print("Étape 5 terminée ! 'visuel_wordcloud_global.png' et 'visuel_tfidf_opposition.png' ont été créés.")

if __name__ == "__main__":
    main()