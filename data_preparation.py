import pandas as pd
import re

def clean_text_artifacts(text):
    """Supprime les artefacts d'encodage comme <U+0097>."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<U\+[0-9A-Fa-f]{4}>', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print("--- Étape 1 : Chargement des données ---")
    df = pd.read_csv("inaug_speeches.csv", index_col=0, encoding='latin1')
    
    print(f"Nombre de discours chargés : {len(df)}")
    print("Colonnes disponibles :", df.columns.tolist())
    
    df['text_clean'] = df['text'].apply(clean_text_artifacts)

    df['Year'] = df['Date'].str.extract(r'(\d{4})').astype(int)
    df.to_csv("data_step1.csv", index=False)
    print("Étape 1 terminée avec succès ! Fichier 'data_step1.csv' créé.")

if __name__ == "__main__":
    main()