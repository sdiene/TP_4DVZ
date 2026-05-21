# 02_nlp_preprocessing.py
import pandas as pd
import spacy
from tqdm import tqdm
nlp = spacy.load("en_core_web_sm")

def process_discourse(text):
    """Tokenise, nettoie, lemmatise et extrait POS/NER d'un texte."""
    doc = nlp(text)
    tokens_valides = []
    for token in doc:
        if not token.is_stop and not token.is_punct and not token.is_space:
            tokens_valides.append(token.lemma__.lower())
    entities = [ent.text for ent in doc.ents if ent.label_ in ['GPE', 'ORG', 'PERSON']]
    
    return " ".join(tokens_valides), " ".join(entities)

def main():
    print("--- Étape 2 : Prétraitement NLP (spaCy) ---")
    df = pd.read_csv("data_step1.csv")
    tqdm.pandas()
    
    print("Traitement des discours en cours (Tokenisation, Lemmatisation, POS, NER)...")
    resultats = df['text_clean'].progress_apply(process_discourse)
    df['tokens_lemmatized'] = [r[0] for r in resultats]
    df['entities_extracted'] = [r[1] for r in resultats]
    df.to_csv("data_processed.csv", index=False)
    print("Étape 2 terminée ! Les données nettoyées sont dans 'data_processed.csv'.")

if __name__ == "__main__":
    main()