import matplotlib.pyplot as plt
import seaborn as sns


def visualiser_thermosensibilite(df):
    """
    Génère un nuage de points (Scatter Plot) pour visualiser la relation
    entre la Température (X) et la Consommation (Y).
    """
    print("📊 Génération du graphique de thermosensibilité...")

    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        data=df,
        x='Température',
        y='Consommation',
        hue='Région',
        alpha=0.4,
        s=16,
        palette='tab20'
    )

    plt.axvline(x=15, color='black', linestyle='--',
                linewidth=1.5, label='Seuil de chauffage (15°C)')
    plt.title(
        "Consommation électrique vs Température (2016-2024)", fontsize=16)
    plt.xlabel("Température Moyenne Journalière (°C)", fontsize=12)
    plt.ylabel("Consommation (MW)", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Région')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
