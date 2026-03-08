import matplotlib.pyplot as plt
import seaborn as sns

def visualiser_thermosensibilite(df):
    """
    Génère un nuage de points (Scatter Plot) pour visualiser la relation
    entre la Température (X) et la Consommation (Y).
    """
    print("📊 Génération du graphique de thermosensibilité...")

    plt.figure(figsize=(12, 8))

    # On utilise les noms de colonnes exacts de ton dataset (Majuscules)
    # palette='tab20' permet de bien distinguer les 12 régions
    sns.scatterplot(
        data=df, 
        x='Température', 
        y='Consommation', 
        hue='Région', 
        alpha=0.3,  # Transparence pour voir la densité
        s=15,       # Taille des points
        palette='tab20'
    )

    # Ajout d'une limite visuelle à 15°C (Seuil de chauffage habituel)
    plt.axvline(x=15, color='black', linestyle='--', linewidth=1.5, label='Seuil de chauffage (15°C)')

    # Titres et Labels
    plt.title("Thermosensibilité : Consommation électrique vs Température (2016-2024)", fontsize=16)
    plt.xlabel("Température Moyenne Journalière (°C)", fontsize=12)
    plt.ylabel("Consommation (MW)", fontsize=12)
    
    # Légende déplacée sur le côté pour ne pas cacher les points
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Région')

    # Grille et mise en page
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Affichage
    plt.show()