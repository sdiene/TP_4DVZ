import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def detecter_sentiment(text):
    """Calcule le score de polarité du texte (-1 négatif, 0 neutre, 1 positif)."""
    if not isinstance(text, str):
        return 0.0
    blob = TextBlob(text)
    return blob.sentiment.polarity

def main():
    print("--- Étape 4 : Analyse Avancée (Sentiment Analysis) ---")
    df = pd.read_csv("data_processed.csv")
    
    print("Calcul de la polarité des sentiments pour chaque discours...")
    df['sentiment_polarity'] = df['text_clean'].apply(detecter_sentiment)
    print("Génération du graphique de sentiment historique...")
    plt.figure()
    sns.regplot(
        data=df, 
        x='Year', 
        y='sentiment_polarity', 
        scatter_kws={'s': 60, 'alpha': 0.6, 'color': 'purple'}, 
        line_kws={'color': 'red', 'linewidth': 2, 'label': 'Tendance générale'}
    )
    
    plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
    plt.title("Évolution du sentiment (Tonalité) des discours d'investiture américains", fontsize=14, fontweight='bold')
    plt.xlabel("Année de l'investiture")
    plt.ylabel("Score de Sentiment (Optimiste > 0 > Sombre)")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("visuel_analyse_avancee_sentiment.png", dpi=300)
    plt.close()
    df.to_csv("data_final_results.csv", index=False)
    print("Étape 4 terminée ! Graphique 'visuel_analyse_avancee_sentiment.png' créé.")
    print("Fichier de données global sauvegardé sous 'data_final_results.csv'.")

if __name__ == "__main__":
    main()