# trend-detection

Détection de tendances TikTok : repérer des groupes de vidéos similaires (même son, format ou sujet) dont la popularité croît plus vite que la normale.

## Accès à l’API de recherche TikTok

La collecte utilise le Research API officiel. Il faut d’abord obtenir l’approbation de TikTok pour un projet de recherche ; un compte développeur seul ne suffit pas. Les institutions universitaires de l’Espace économique européen peuvent candidater, sous réserve des critères de recherche indépendante, non commerciale et d’intérêt public de TikTok. La demande peut prendre plusieurs semaines.

1. Consulte les [critères et la procédure de candidature](https://developers.tiktok.com/products/research-api/).
2. Après approbation, récupère le `Client key` et le `Client secret` du projet autorisé.
3. Crée `.env` à partir de `.env.example` et renseigne ces identifiants. Ne partage pas ce fichier et ne le committe pas.

## Installation

```powershell
py -m pip install python-dotenv
Copy-Item .env.example .env
```

## Collecte

```powershell
py collect\collect_tiktok_research_api.py --hashtag dance --count 30
```

Par défaut, la recherche porte sur les 30 derniers jours complets, en excluant les deux derniers jours. Tu peux préciser une période, au format UTC `YYYYMMDD` :

```powershell
py collect\collect_tiktok_research_api.py --hashtag dance --start-date 20261001 --end-date 20261030
```

L’API limite une recherche à 30 jours d’intervalle et à 100 vidéos par requête ; le script pagine si `--count` dépasse 100. Les résultats sont enregistrés dans `data/raw/`. Les données sont archivées : les nouvelles vidéos peuvent mettre jusqu’à 48 heures à apparaître et les statistiques peuvent avoir jusqu’à 10 jours de retard.

La collecte requiert le scope `research.data.basic` et un projet Research API approuvé. Consulte la [documentation de démarrage](https://developers.tiktok.com/docs/en/research-api-get-started) et la [spécification de recherche de vidéos](https://developers.tiktok.com/docs/en/research-api-specs-query-videos).

## Candidats YouTube Shorts

Le collecteur YouTube utilise l’API officielle. Dans Google Cloud, crée un projet, active **YouTube Data API v3** et génère une clé API. Ajoute-la à `.env` sous `YOUTUBE_API_KEY`.

```powershell
py collect\youtube_shorts.py --query "dance #shorts" --count 30
```

Le script recherche des vidéos puis conserve les candidates d’une durée maximale de 180 secondes. YouTube Data API ne marque pas directement une vidéo comme Short : la durée seule ne confirme donc pas son format vertical/carré. Le script collecte les métadonnées et compteurs publics, sans télécharger les fichiers vidéo. La recherche est limitée par le quota Google Cloud ; le paramètre `--max-pages` (3 par défaut) borne le nombre de pages recherchées. Consulte la [documentation YouTube Data API](https://developers.google.com/youtube/v3/getting-started) et la [référence de recherche](https://developers.google.com/youtube/v3/docs/search/list).
