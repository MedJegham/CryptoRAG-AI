# Évaluation T1–T5 — analyse manuelle et historique des itérations

Les fichiers `evaluation_<tag>.json` / `.md` contiennent les sorties brutes (réponses copiées
telles quelles, chunks récupérés, similarités). Ce document ajoute l'appréciation **manuelle**
de l'exactitude des réponses, que le script ne peut pas juger seul.

Configuration commune : corpus de 5 documents (≈ 21 pages), 103 chunks (800 / 150 caractères),
`all-MiniLM-L6-v2` (384 dim.), ChromaDB (cosinus), Top-k = 4, seuil de similarité = 0,30,
LLM Groq `openai/gpt-oss-120b` (température 0,1).

## 1. Historique des itérations (aucun échec masqué)

| Itération | Changement | T1 | T2 | T3 | T4 | T5 | Réussite auto |
|---|---|---|---|---|---|---|---|
| `baseline_no_translation` | Question française embarquée directement | ❌ refus par le seuil (sim. max 0,294 < 0,30) | ✅ | ✅ | ❌ citations au format `【Source 3】` non reconnues | ✅ refus (seuil) | 3/5 |
| `v2_translation` | + traduction de la requête en anglais (LLM) + normalisation des citations + consigne « crochets ASCII » | ⚠️ réponse correcte (double dépense, p. 1) mais top-1 = Ethereum (1/4 chunk Bitcoin) | ✅ | ✅ (2/4 chunks Solana parasites) | ✅ | ✅ refus (LLM) | 4/5 |
| `final` | + en-tête contextuel (titre du document + page/section) ajouté au texte embarqué | ⚠️ retrieval 3/4 Bitcoin mais réponse incomplète | ✅ | ✅ 4/4 Ethereum | ✅ | ✅ refus (LLM) | 4/5 |

**Causes identifiées**

- *Baseline T1* : `all-MiniLM-L6-v2` est un modèle anglophone ; une question en français rapproche
  mal les chunks anglais (similarités 0,21–0,29). La traduction de la requête fait passer la
  similarité maximale à 0,48–0,54.
- *Baseline T4* : `gpt-oss-120b` écrit parfois ses citations avec des crochets pleine chasse
  (`【Source 3】`) ; le parseur ne les reconnaissait pas → sources jugées absentes.
- *v2 T1 / T3* : sans contexte, un passage du whitepaper Ethereum qui *parle de* Bitcoin
  ressemble autant à la question que le whitepaper Bitcoin ; de même, les passages Solana sur
  les « transactions » remontaient pour une question Ethereum. L'en-tête contextuel corrige T3
  (4/4) et améliore T1 (3/4).
- *final T1* : les deux passages qui nomment explicitement « the double-spending problem »
  (résumé, `bitcoin_whitepaper_0000`, et fin de l'introduction, `bitcoin_whitepaper_0004`) ne
  sont pas dans le top-8 pour la requête « What problem is Bitcoin trying to solve? ». Le LLM
  répond donc à partir de l'introduction (besoin d'un tiers de confiance, fraude,
  réversibilité) : réponse fidèle aux passages, mais incomplète par rapport à la réponse
  attendue. Limite du modèle d'embedding (petit modèle, requête vague), pas du prompt.

## 2. Appréciation manuelle de l'itération `final`

| Test | Retrieval pertinent ? | Réponse exacte ? | Sources correctes ? | Source inventée ? |
|---|---|---|---|---|
| T1 | Partiellement : 3/4 chunks Bitcoin (p. 3, p. 6, p. 1) + 1 chunk Ethereum (rang 2) ; les passages « double-spending problem » ne sont pas récupérés | Partiellement : explique le besoin d'un tiers de confiance pour les paiements en ligne, sans nommer la double dépense | Partiellement : [Source 4] Bitcoin p. 1 correcte ; [Source 2] (intro du whitepaper Ethereum) citée pour « consensus distribué », ce que dit bien ce passage, mais ce n'est pas le document attendu | Non |
| T2 | Oui : 4/4 chunks Bitcoin p. 3 (section 4 Proof-of-Work, section 5 Network) | Oui : horodatage distribué, « one-CPU-one-vote », chaîne la plus longue = décision majoritaire, modifier un bloc impose de refaire le travail de tous les blocs suivants. Une phrase (« filtre de validité ») surinterprète légèrement l'étape 5 du protocole | Oui (p. 3) | Non |
| T3 | Oui : 4/4 chunks Ethereum (Blockchain and Mining, Accounts, Messages and Transactions, Code Execution) | Oui, réponse multi-passages : transaction signée → message vers un compte contrat → le code s'active → exécution par l'EVM dans la fonction de transition d'état → modification de l'état, limitée par le gaz | Oui | Non |
| T4 | Oui : 4/4 chunks Solana (Confirmation & finality ×2, Settlement and finality ×2) | Oui : bloc certifié par les validateurs, irréversible, ≈ 150 ms, transfert considéré comme réglé à `finalized`, fenêtre de validité du blockhash | Oui | Non |
| T5 | Sans objet (aucun passage ne contient la réponse) ; similarité max 0,344 > seuil → le refus vient du LLM | Oui : refus explicite | Oui : aucune source citée | Non |

## 3. Comportement du seuil de pertinence (`results/threshold_study.json`)

| Question | Similarité max (avec traduction) | Décision du seuil 0,30 |
|---|---|---|
| T1–T4 (dans le corpus) | 0,477 – 0,720 | passe |
| T5 (prix du Bitcoin en 2030) | 0,344 | passe → refus par le prompt |
| Tarte Tatin / Coupe du monde 2018 / capitale de l'Australie | 0,097 – 0,164 | refus sans appel au LLM |

Le seuil écarte les questions **hors domaine**, mais pas une question **dans le domaine dont
la réponse est absente** (T5 partage le vocabulaire « Bitcoin ») : pour ce cas, c'est la
règle n° 4 du prompt qui produit le refus. Le seuil n'a pas été ajusté sur T5 (0,35 l'aurait
« fait passer » artificiellement) afin de ne pas sur-optimiser sur le jeu de test.
