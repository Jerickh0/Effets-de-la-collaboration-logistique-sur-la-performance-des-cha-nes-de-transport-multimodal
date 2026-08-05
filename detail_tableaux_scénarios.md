# Dictionnaire des données — `scenario_engine`

Référence des colonnes produites par `to_summary_df` (une ligne par scénario) et
`to_long_df` (une ligne par couple scénario × entreprise). Pour chaque valeur :
ce qu'elle représente et comment elle est calculée.

---

## Conventions et préliminaires

**Modèle.** Chaque entreprise $i$ a une demande aléatoire $D_i \sim \mathcal{N}(\mu_i, \sigma_i^2)$.
Trois coûts unitaires interviennent :

- $c_{\text{train}}$ : coût par unité de **capacité ferroviaire réservée** (coût de
  sur-stockage). C'est un **scalaire** : une seule valeur pour tout le scénario.
- $c_{ph,i}$ : coût de pré/post-acheminement, payé par unité **effectivement acheminée
  par le train**.
- $c_{truck,i}$ : coût par unité de **débordement** traitée par camion.

**Tri par priorité.** Avant tout calcul, les entreprises sont triées par $c_u$
**décroissant**. L'étiquette `E1` est attribuée *après* le tri : `E1` est donc toujours
l'entreprise la plus prioritaire du scénario, `Ek` la moins prioritaire.

**Quantités de base** (avec $z = \Phi^{-1}(\text{CR})$ le quantile normal, $\Phi$ la CDF
normale standard) :

- Ratio critique : $\text{CR}_i = \dfrac{c_{u,i}}{c_{u,i} + c_{\text{train}}}$ où
  $c_{u,i} = c_{truck,i} - c_{\text{train}} - c_{ph,i}$ (coût de sous-capacité).
- Fonction de perte normale standard : $L(z) = \varphi(z) - z\,(1 - \Phi(z))$, avec
  $\varphi$ la densité normale standard.
- Débordement espéré (newsvendor) : $E[(D-q)^+] = \sigma\,L\!\left(\frac{q-\mu}{\sigma}\right)$.
- Sommes cumulées (cas collaboratif) : $S_i = D_1 + \dots + D_i$, donc
  $S_i \sim \mathcal{N}\!\left(\sum_{j\le i}\mu_j,\ \sum_{j\le i}\sigma_j^2\right)$.

**Cas non-collaboratif (NC).** Chaque entreprise résout son propre problème newsvendor,
indépendamment des autres.

**Cas collaboratif (C).** Une capacité ferroviaire **commune** $Q_c$ est partagée ; les
entreprises sont servies dans l'ordre de priorité, le débordement étant repoussé vers le
bas de la file.

> **Remarque importante (corrigée).** `to_long_df` contient bien la colonne
> $c_{\text{train}}$ (`scenario_engine.py`, `to_long_df` : `"c_train": r.params.c_train`) —
> une version antérieure de ce document affirmait à tort qu'elle en était absente et
> qu'il fallait la reconstruire. C'est une valeur scalaire du scénario, répétée sur
> chaque ligne (constante au sein d'un même `scenario_id`). L'identité
> $c_{\text{train}} = c_{truck} - c_{ph} - c_u$ reste vraie par construction
> (`generate_scenario` : $c_{truck} = c_{ph} + c_{\text{train}} + c_u$) et peut servir de
> simple contrôle de cohérence, mais n'est plus nécessaire pour obtenir la colonne.

---

## `to_summary_df` — une ligne par scénario

### Identification

- **`scenario_id`** — Identifiant entier du scénario (0, 1, 2, …), dans l'ordre de
  génération du `run_batch`.
- **`is_homogeneous`** — Booléen. `True` si le scénario a été généré en mode homogène
  (tous les $c_{ph}$ égaux et tous les $c_u$ égaux entre entreprises), `False` sinon.
- **`failed`** — Booléen. `True` si le solveur collaboratif (`solve_normal`) a levé une
  exception ; dans ce cas toutes les colonnes dépendant du cas collaboratif valent `NaN`,
  mais les colonnes NC restent valides (le scénario n'est jamais supprimé).
- **`failure_reason`** — Chaîne de caractères décrivant l'erreur du solveur, ou `None` si
  le scénario a réussi.

### Caractéristiques du scénario (paramètres)

- **`n_companies`** — Nombre d'entreprises $k$ du scénario. Calcul : `len(mus)`.
- **`cu_heterogeneity`** — Hétérogénéité des coûts de sous-capacité, mesurée par
  l'écart-type des $c_u$ entre entreprises : $\operatorname{std}(c_{u,1}, \dots, c_{u,k})$.
  Vaut 0 en mode homogène.
- **`pooling_ratio`** — Ratio de mutualisation de la variance :
  $\dfrac{\sqrt{\sum_i \sigma_i^2}}{\sum_i \sigma_i}$. Mesure le bénéfice potentiel du
  regroupement de la demande. Vaut 1 pour une seule entreprise et tend vers $1/\sqrt{k}$
  quand les $\sigma_i$ sont égaux ; **plus il est bas, plus la mutualisation réduit la
  variance relative** (et donc le besoin de camions).

### Ratios critiques (issus du cas NC)

- **`mean_CR`** — Moyenne des ratios critiques $\text{CR}_i$ sur les entreprises :
  $\frac{1}{k}\sum_i \text{CR}_i$.
- **`std_CR`** — Écart-type des $\text{CR}_i$ (dispersion des ratios critiques). Vaut 0 en
  mode homogène.
- **`top_CR`** — Ratio critique de l'entreprise **la plus prioritaire** ($\text{CR}$ de
  `E1`, soit `CR[0]` après tri). À manier avec prudence : c'est un proxy composite, pas un
  facteur causal isolé.

### Résultats — quantités

- **`tot_qty_nc`** — Capacité ferroviaire totale réservée dans le cas NC : somme des
  quantités individuelles optimales, $\sum_i q_i^{NC}$ avec
  $q_i^{NC} = \mu_i + z_i\,\sigma_i$.
- **`qty_c`** — Capacité ferroviaire **commune** optimale $Q_c$ dans le cas collaboratif,
  obtenue par `solve_normal` (recherche de la capacité annulant le coût marginal agrégé).
  `NaN` si échec.
- **`delta`** — Écart de quantité : $Q_c - \text{tot\_qty\_nc}$. C'est la grandeur centrale
  de l'étude : la collaboration augmente-t-elle la capacité ferroviaire totale réservée ?
- **`delta_pct`** — Le même écart en pourcentage :
  $100 \times \dfrac{Q_c - \text{tot\_qty\_nc}}{\text{tot\_qty\_nc}}$.
- **`holds`** — Booléen : `True` si `delta > 0` (i.e. $Q_c > \sum_i q_i^{NC}$). C'est la
  propriété « H » dont on teste la fréquence de validation.

### Résultats — coûts

- **`tot_cost_nc`** — Coût total espéré dans le cas NC : $\sum_i \text{cost}_i^{NC}$ (voir
  `cost_nc` dans `to_long_df` pour la décomposition).
- **`tot_cost_c_mode1`** — Coût total espéré dans le cas collaboratif, répartition du coût
  train en **mode 1** (équirépartie).
- **`tot_cost_c_mode2`** — Idem, répartition du coût train en **mode 2** (au prorata de
  l'utilisation du train).
  > Le mode de répartition ne change que la *ventilation* du coût train entre entreprises :
  > **`tot_cost_c_mode1` et `tot_cost_c_mode2` sont égaux** (la somme $Q_c\,c_{\text{train}}$
  > est identique dans les deux modes). Idem pour $Q_c$ et le nombre total de camions.
- **`cost_delta_pct_mode1`** — Variation relative du coût total liée à la collaboration :
  $100 \times \dfrac{\text{tot\_cost\_c\_mode1} - \text{tot\_cost\_nc}}{\text{tot\_cost\_nc}}$.
  Une valeur **négative** signifie une économie. (Identique en mode 2, le total étant le même.)

### Résultats — camions

- **`tot_n_trucks_nc`** — Nombre total espéré de camions dans le cas NC :
  $\sum_i \sigma_i\,L\!\left(\frac{q_i^{NC}-\mu_i}{\sigma_i}\right)$ (somme des débordements
  espérés individuels).
- **`tot_n_trucks_c`** — Nombre total espéré de camions dans le cas collaboratif :
  $E[(S_k - Q_c)^+]$, le débordement espéré de la demande agrégée au-delà de la capacité
  commune.
  > La réduction de camions due à la collaboration s'obtient par
  > `tot_n_trucks_nc - tot_n_trucks_c`.

---

## `to_long_df` — une ligne par entreprise (× scénario)

### Identification et paramètres

- **`scenario_id`** — Identifiant du scénario auquel appartient l'entreprise.
- **`is_homogeneous`** — Booléen, hérité du scénario (voir ci-dessus).
- **`failed`** — Booléen, hérité du scénario. Si `True`, les colonnes collaboratives
  (`Q_c`, `cost_c`, `c_*_i_c`, `n_trucks_c`) valent `NaN`.
- **`company`** — Étiquette de l'entreprise (`E1`, `E2`, …) attribuée **après tri par
  priorité** : `E1` = la plus prioritaire (plus grand $c_u$).
- **`priority_rank`** — Rang de priorité, indexé à partir de 0 : `0` = entreprise la plus
  prioritaire, `k-1` = la moins prioritaire.
- **`mu`** — Moyenne de la demande $\mu_i$.
- **`sigma`** — Écart-type de la demande $\sigma_i$.
- **`c_ph`** — Coût unitaire de pré/post-acheminement $c_{ph,i}$.
- **`c_truck`** — Coût unitaire camion $c_{truck,i}$.
- **`c_u`** — Coût de sous-capacité : $c_{u,i} = c_{truck,i} - c_{\text{train}} - c_{ph,i}$.
  C'est le critère de tri (décroissant).
- **`CR`** — Ratio critique : $\text{CR}_i = \dfrac{c_{u,i}}{c_{u,i} + c_{\text{train}}}$.
  Sous les hypothèses du modèle, $\text{CR}_i < 0{,}5$.

### Résultats non-collaboratifs (par entreprise)

- **`q_nc`** — Quantité ferroviaire optimale réservée en solo :
  $q_i^{NC} = \mu_i + z_i\,\sigma_i$, avec $z_i = \Phi^{-1}(\text{CR}_i)$.
- **`cost_nc`** — Coût total espéré de l'entreprise en solo :
  $c_{\text{train}}\,q_i^{NC} + c_{ph,i}\,E[\min(D_i,q_i^{NC})] + c_{truck,i}\,E[(D_i-q_i^{NC})^+]$.
  Égal à la somme des trois colonnes suivantes.
- **`c_train_i_nc`** — Composante train du coût NC : $q_i^{NC} \times c_{\text{train}}$
  (coût de la capacité réservée).
- **`c_ph_i_nc`** — Composante pré/post-acheminement du coût NC :
  $E[\min(D_i, q_i^{NC})] \times c_{ph,i}$, où $E[\min(D_i,q_i^{NC})] = \mu_i - \sigma_i L(z_i)$
  (demande espérée acheminée par train).
- **`c_truck_i_nc`** — Composante camion du coût NC :
  $E[(D_i - q_i^{NC})^+] \times c_{truck,i} = \sigma_i L(z_i) \times c_{truck,i}$.
- **`n_trucks_nc`** — Nombre espéré de camions en solo :
  $E[(D_i - q_i^{NC})^+] = \sigma_i\,L(z_i)$. (Identité : `c_truck_i_nc = n_trucks_nc × c_truck`.)

### Résultats collaboratifs (par entreprise)

Les valeurs ci-dessous dépendent du `repart_mode` choisi à l'appel de `to_long_df`
(défaut : mode 1) **uniquement pour la part train** ; `Q_c` et les composantes ph/truck en
sont indépendants.

- **`Q_c`** — Capacité ferroviaire **commune** $Q_c$ du scénario (même valeur pour toutes
  les entreprises d'un scénario). Voir `qty_c` ci-dessus.
- **`cost_c`** — Coût espéré **alloué** à l'entreprise dans le cas collaboratif. Somme des
  trois composantes suivantes.
- **`c_train_i_c`** — Part du coût train allouée à l'entreprise.
  - Mode 1 (équiréparti) : $\dfrac{Q_c\,c_{\text{train}}}{k}$, identique pour toutes.
  - Mode 2 (au prorata de l'usage du train) :
    $\dfrac{\text{int\_before}_i}{\sum_j \text{int\_before}_j}\,Q_c\,c_{\text{train}}$.
- **`c_ph_i_c`** — Composante pré/post-acheminement collaborative :
  $c_{ph,i} \times \text{int\_before}_i$, où
  $\text{int\_before}_i = E[\min(S_i,Q_c)] - E[\min(S_{i-1},Q_c)]$ est la part de demande
  servie par le train attribuable à l'entreprise $i$ dans l'ordre de priorité.
- **`c_truck_i_c`** — Composante camion collaborative :
  $c_{truck,i} \times \text{int\_after}_i$, où
  $\text{int\_after}_i = E[(S_i - Q_c)^+] - E[(S_{i-1} - Q_c)^+]$ est le débordement
  marginal attribuable à l'entreprise $i$. (Identité : `c_truck_i_c = n_trucks_c × c_truck`.)
- **`n_trucks_c`** — Nombre espéré de camions attribué à l'entreprise dans le cas
  collaboratif : $E[(S_i - Q_c)^+] - E[(S_{i-1} - Q_c)^+]$ (débordement marginal). La somme
  sur les entreprises donne `tot_n_trucks_c`.

> Les quantités $\text{int\_before}_i$ et $\text{int\_after}_i$ sont calculées en **forme
> fermée** (fonction de perte normale $L$), et non par intégration numérique. Elles
> vérifient l'identité exacte $\text{int\_before}_i + \text{int\_after}_i = \mu_i$.

---

## Identités de cohérence (utiles pour les tests)

Toutes vérifiées numériquement à la précision machine :

1. **Décomposition NC** : `cost_nc = c_train_i_nc + c_ph_i_nc + c_truck_i_nc`.
2. **Décomposition C** : `cost_c = c_train_i_c + c_ph_i_c + c_truck_i_c`.
3. **Camions NC** : `c_truck_i_nc = n_trucks_nc × c_truck`.
4. **Camions C** : `c_truck_i_c = n_trucks_c × c_truck` (relie les deux chemins de calcul
   indépendants `expected_cost_c` et `expected_n_trucks_c`).
5. **Forme fermée** : `c_ph_i_c / c_ph + c_truck_i_c / c_truck = mu`
   (soit $\text{int\_before}_i + \text{int\_after}_i = \mu_i$).
6. **Hypothèse de modèle** : `CR < 0.5` pour toutes les entreprises.
7. **Agrégation** : `tot_qty_nc = Σ q_nc`, `tot_cost_nc = Σ cost_nc`,
   `tot_n_trucks_nc = Σ n_trucks_nc`, `tot_n_trucks_c = Σ n_trucks_c`.
