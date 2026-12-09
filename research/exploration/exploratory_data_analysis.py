"""EDA locale du jeu SEC Form D, sans entraînement ni téléchargement."""
from pathlib import Path
import argparse
import json
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_classif

ROOT = Path(__file__).resolve().parents[2]
SEC = ROOT / "sec_form_d"
IDENTIFIERS = ["accession_number", "cik", "file_number", "filing_date"]
TARGET = "target_24m"
CATEGORIES = ["industry", "entity_type", "state_or_country", "incorporation_jurisdiction",
              "incorporation_age_category", "revenue_range"]
FLAGS = """offering_over_one_year has_nonaccredited_investors includes_debt includes_options
includes_acquirable_securities includes_other_securities offering_amount_unavailable""".split()
HISTORY = """previous_round_count previous_reported_funding previous_average_round_amount
previous_single_round_amount days_since_last_round days_since_first_observed_round funding_growth_rate""".split()
FINANCIAL = """offering_amount amount_sold amount_remaining minimum_investment investor_count company_age
previous_round_count previous_reported_funding days_since_last_round funding_completion_rate funding_growth_rate
related_person_count executive_count director_count promoter_count""".split()

# Provenance vérifiable dans le merge SEC ou formule à contrôler dans le CSV.
METADATA = """accession_number|Accession de la déclaration|ACCESSIONNUMBER
cik|Identifiant de l’émetteur principal|CIK
file_number|Numéro de dossier de l’opération|FILE_NUM
filing_date|Jour de dépôt de la déclaration|FILING_DATE
industry|Groupe d’activité déclaré|INDUSTRYGROUPTYPE
entity_type|Forme juridique de l’émetteur|ENTITYTYPE
state_or_country|État américain ou code de pays déclaré|STATEORCOUNTRY
incorporation_jurisdiction|Juridiction de constitution|JURISDICTIONOFINC
incorporation_age_category|Tranche de temps depuis la constitution|YEAROFINC_TIMESPAN_CHOICE
revenue_range|Tranche de revenus déclarée, refus de divulguer inclus|REVENUERANGE
offering_amount|Montant de l’offre en USD nominaux|TOTALOFFERINGAMOUNT
amount_sold|Montant vendu au dépôt en USD nominaux|TOTALAMOUNTSOLD
amount_remaining|Montant restant à vendre en USD nominaux|TOTALREMAINING
minimum_investment|Minimum accepté par investisseur en USD|MINIMUMINVESTMENTACCEPTED
investor_count|Nombre d’investisseurs déjà engagés|TOTALNUMBERALREADYINVESTED
nonaccredited_investor_count|Nombre d’investisseurs non accrédités déclarés|NUMBERNONACCREDITEDINVESTORS
sales_commission|Commissions déclarées en USD|SALESCOMM_DOLLARAMOUNT
finders_fee|Honoraires d’intermédiation déclarés en USD|FINDERSFEE_DOLLARAMOUNT
proceeds_for_related_persons|Produit déclaré utilisé pour des personnes liées en USD|GROSSPROCEEDSUSED_DOLLARAMOUNT
related_person_count|Nombre de personnes liées déclarées|NUM_RELATED_PERSONS
executive_count|Nombre de dirigeants déclarés|NUM_EXECUTIVE_OFFICERS
director_count|Nombre d’administrateurs déclarés|NUM_DIRECTORS
promoter_count|Nombre de promoteurs déclarés|NUM_PROMOTERS
issuer_count|Nombre d’émetteurs sur la déclaration|NUM_ISSUERS
offering_over_one_year|Offre prévue au-delà d’un an|MORETHANONEYEAR
has_nonaccredited_investors|Offre déclarant des investisseurs non accrédités|HASNONACCREDITEDINVESTORS
includes_debt|Dette incluse dans l’offre|ISDEBTTYPE
includes_options|Options incluses dans l’offre|ISOPTIONTOACQUIRETYPE
includes_acquirable_securities|Titres susceptibles d’être acquis inclus|ISSECURITYTOBEACQUIREDTYPE
includes_other_securities|Autres titres inclus|ISOTHERTYPE
filing_year|Année de dépôt|FILING_DATE
filing_month|Mois civil de dépôt|FILING_DATE
company_age|Âge approximatif en années au dépôt|FILING_DATE et YEAROFINC_VALUE_ENTERED
days_from_first_sale_to_filing|Jours entre première vente et dépôt|SALE_DATE et FILING_DATE
offering_amount_unavailable|Indicateur d’indisponibilité du montant offert|TOTALOFFERINGAMOUNT
funding_completion_rate|Montant vendu divisé par montant offert|amount_sold / offering_amount
average_investment|Montant vendu moyen par investisseur|amount_sold / investor_count
nonaccredited_investor_share|Part d’investisseurs non accrédités|nonaccredited_investor_count / investor_count
commission_share|Part du montant vendu affectée aux commissions, définition exacte à vérifier|sales_commission / amount_sold
log_amount_sold|Transformation logarithmique du montant vendu|log1p(amount_sold)
log_offering_amount|Transformation logarithmique du montant offert|log1p(offering_amount)
previous_round_count|Nombre d’opérations antérieures observées|Historique du CIK
previous_reported_funding|Somme des montants historiques reportés en USD|Historique du CIK
previous_average_round_amount|Montant moyen des opérations antérieures|Historique du CIK
days_since_last_round|Jours écoulés depuis la dernière opération observée|Historique du CIK
days_since_first_observed_round|Jours écoulés depuis la première opération observée|Historique du CIK
previous_single_round_amount|Montant de la dernière opération observée|Historique du CIK
funding_growth_rate|Croissance relative du montant vendu depuis l’opération précédente|Montant courant et dernier montant historique
target_24m|Indicateur d’une nouvelle déclaration éligible dans les 24 mois|Futurs dépôts du CIK, définition auditée empiriquement"""
DEFINITIONS = {name: (definition, origin) for name, definition, origin in
               (line.split("|") for line in METADATA.splitlines())}


class Output:
    def __init__(self, path):
        self.path = Path(path)
        for folder in ["tables", "figures"]:
            (self.path / folder).mkdir(parents=True, exist_ok=True)

    def table(self, name, frame):
        frame.to_csv(self.path / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig")

    def figure(self, name, fig):
        fig.savefig(self.path / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def report(self, name, content):
        (self.path / f"{name}.md").write_text(content, encoding="utf-8")


def load_dataset(path):
    df = pd.read_csv(path, dtype={name: "string" for name in IDENTIFIERS[:3] + CATEGORIES},
                     parse_dates=["filing_date"])
    if set(df) != set(DEFINITIONS) or not df[TARGET].isin([0, 1]).all():
        raise ValueError("Le schéma ou la cible du CSV a changé.")
    if df["filing_date"].isna().any():
        raise ValueError("Des dates de dépôt manquent, impossible de réserver le test.")
    return df


def temporal_split(df, coverage):
    dates = df.filing_date
    end = dates + pd.DateOffset(months=24)
    validation, test = pd.Timestamp("2020-01-01"), pd.Timestamp("2024-01-01")
    return pd.Series(np.select(
        [end > coverage, end < validation, (dates >= validation) & (end < test), dates >= test],
        ["ineligible", "train", "validation", "test"], default="purge"), index=df.index)


def structural_masks(df, ambiguous_previous_day):
    no_history = df.previous_round_count.eq(0)
    return {
        "previous_average_round_amount": no_history,
        "previous_single_round_amount": no_history | ambiguous_previous_day,
        "days_since_last_round": no_history,
        "funding_growth_rate": no_history | ambiguous_previous_day | df.previous_single_round_amount.eq(0),
        "funding_completion_rate": df.offering_amount.eq(0),
        "average_investment": df.investor_count.eq(0),
        "nonaccredited_investor_share": df.investor_count.eq(0),
        "commission_share": df.amount_sold.eq(0),
        "nonaccredited_investor_count": df.has_nonaccredited_investors.eq(0),
    }


def treatment(name, missing, distinct, partners):
    if name in HISTORY:
        return "Review", "Vérifier reconstruction à date, couverture et règles de dédoublonnage. Conserver l’absence structurelle séparément."
    if name in ["filing_year", "filing_month"]:
        return "Review", "Tester la stabilité hors période et comparer une spécification sans proxy calendaire."
    if distinct <= 1:
        return "Drop", "Aucune variation observée dans le développement."
    if name in CATEGORIES:
        return "Transform", "Encoder sur train avec modalités rare, inconnue et manquante séparées."
    if name in FLAGS:
        return "Review", "Conserver les modalités binaires et vérifier la distinction entre non et non renseigné."
    if name in structural_masks_columns:
        return "Transform", "Conserver un indicateur de non-applicabilité et vérifier le dénominateur avant tout traitement."
    if name == "days_from_first_sale_to_filing":
        return "Review", "Vérifier les délais négatifs et la disponibilité de la date de vente."
    if name.startswith("log_") or name in FINANCIAL[:4] or name in [
        "sales_commission", "finders_fee", "proceeds_for_related_persons"
    ]:
        return "Transform", "Étudier log1p pour les valeurs non négatives et comparer les représentations redondantes sur train."
    if missing > 0.3:
        return "Review", "Contrôler le mécanisme de report avant de choisir une imputation sur train."
    if partners:
        return "Review", "Comparer cette mesure à ses variables corrélées sur les fenêtres de développement."
    return "Keep", "Conserver comme candidate. Préserver les valeurs manquantes jusqu’au pipeline de modélisation."


structural_masks_columns = {"funding_completion_rate", "average_investment", "nonaccredited_investor_share", "commission_share"}


def describe(df, dev, ambiguous_previous_day, out):
    numeric = [c for c in df.select_dtypes(include="number") if c != TARGET]
    clean = df[numeric].replace([np.inf, -np.inf], np.nan)
    stats_frame = clean.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    stats_frame = stats_frame.rename(columns={"50%": "median"})
    stats_frame["skewness"] = clean.skew()
    stats_frame["excess_kurtosis"] = clean.kurt()
    out.table("descriptive_statistics", stats_frame.rename_axis("feature").reset_index())
    counts = df.groupby("cik").size().rename("observations")
    out.table("observations_by_company", counts.reset_index())
    out.table("company_funding_distribution", counts.value_counts().sort_index().rename("companies").reset_index())
    duplicate_rows = [
        ("all_columns_development", dev.duplicated(keep=False).sum()),
        ("all_input_columns_full", df.drop(columns=TARGET).duplicated(keep=False).sum()),
        ("accession_number", df.accession_number.dropna().duplicated(keep=False).sum()),
        ("cik_file_number", df.dropna(subset=["cik", "file_number"]).duplicated(["cik", "file_number"], keep=False).sum()),
        ("cik_filing_date", df.dropna(subset=["cik"]).duplicated(["cik", "filing_date"], keep=False).sum()),
    ]
    out.table("duplicate_analysis", pd.DataFrame(duplicate_rows, columns=["check", "rows_in_duplicate_groups"]))
    masks = structural_masks(df, ambiguous_previous_day)
    missing, dictionary = [], []
    for col, (definition, origin) in DEFINITIONS.items():
        scope = "full" if col != TARGET else "development"
        sample = df[col] if col != TARGET else dev[col]
        value_count = sample.value_counts(dropna=False)
        dominance = value_count.iloc[0] / len(sample)
        kind = ("identifier" if col in IDENTIFIERS[:3] else "temporal" if col in ["filing_date", "filing_year", "filing_month"]
                else "categorical" if col in CATEGORIES else "binary" if col in FLAGS + [TARGET] else "numeric")
        role = ("target" if col == TARGET else "reference" if col in IDENTIFIERS else "candidate")
        dictionary.append([col, kind, str(sample.dtype), definition, origin, role, sample.nunique(),
                           dominance, sample.nunique() <= 1, dominance >= .99, scope])
        absent = sample.isna()
        non_applicable = int((absent & masks[col]).sum()) if col in masks else 0
        strategy = ("Écarter des entrées du modèle." if col in IDENTIFIERS else "Ne jamais imputer la cible."
                    if col == TARGET else treatment(col, absent.mean(), sample.nunique(), "")[1])
        missing.append([col, scope, len(sample), absent.sum(), absent.mean(), non_applicable,
                        absent.sum() - non_applicable, dev.loc[dev[TARGET].eq(0), col].isna().mean(),
                        dev.loc[dev[TARGET].eq(1), col].isna().mean(), strategy])
    dictionary = pd.DataFrame(dictionary, columns=["feature", "type", "dtype", "definition", "origin", "role",
                                                  "cardinality", "dominant_fraction_including_na", "constant", "quasi_constant", "scope"])
    missing = pd.DataFrame(missing, columns=["feature", "scope", "rows", "missing_count", "missing_rate",
                                         "structural_missing", "unexplained_missing", "missing_class_0",
                                         "missing_class_1", "recommendation"]).sort_values("missing_rate", ascending=False)
    out.table("data_dictionary", dictionary)
    out.table("missing_values", missing)
    yearly_missing = df.drop(columns=TARGET).isna().groupby(df.filing_date.dt.year).mean()
    out.table("missing_by_year", yearly_missing.rename_axis("year").reset_index())
    cat_rows = []
    for name in CATEGORIES + FLAGS:
        freq = df[name].value_counts(dropna=False).rename("count").reset_index()
        freq.columns = ["category", "count"]
        cat_rows.append(freq.assign(feature=name, fraction=freq["count"] / len(df), rare=freq["count"] / len(df) < .01))
    out.table("category_frequencies", pd.concat(cat_rows, ignore_index=True))
    fig, ax = plt.subplots(figsize=(9, 6))
    top = missing.query("scope == 'full'").head(18)
    ax.barh(top.feature[::-1], 100 * top.missing_rate[::-1], color="#287d8e")
    ax.set(xlabel="Valeurs manquantes (%)", title="Variables les moins renseignées")
    out.figure("missing_values", fig)
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(yearly_missing[top.feature].T * 100, cmap="Blues", ax=ax, cbar_kws={"label": "% manquant"})
    ax.set(xlabel="Année de dépôt", ylabel="")
    out.figure("missing_by_year", fig)
    return numeric, dictionary, missing, counts, duplicate_rows


def outliers(df, numeric, out):
    rows, checks = [], []
    for c in numeric:
        s = df[c].replace([np.inf, -np.inf], np.nan).dropna()
        p01, q1, q3, p99 = s.quantile([.01, .25, .75, .99])
        width = q3 - q1
        low, high = q1 - 1.5 * width, q3 + 1.5 * width
        rows.append([c, len(s), low, high, ((s < low) | (s > high)).sum() if width > 0 else np.nan,
                     p01, p99, (s < p01).sum(), (s > p99).sum(), np.isinf(df[c]).sum(), s.max()])
    out.table("outlier_analysis", pd.DataFrame(rows, columns=["feature", "finite_n", "iqr_lower", "iqr_upper",
              "iqr_flag_n", "p01", "p99", "below_p01", "above_p99", "infinite_n", "maximum"]))
    nonnegative = [c for c in numeric if c not in ["days_from_first_sale_to_filing", "funding_growth_rate"]]
    for c in nonnegative:
        checks.append((f"{c} < 0", df[c].lt(0), "quality_flag"))
    checks.extend([
        ("company_age > 200", df.company_age.gt(200), "quality_flag"),
        ("sale after filing", df.days_from_first_sale_to_filing.lt(0), "review_dates"),
        ("nonaccredited > total investors", df.nonaccredited_investor_count.gt(df.investor_count), "quality_flag"),
        ("positive sales with zero investors", df.amount_sold.gt(0) & df.investor_count.eq(0), "review_reporting"),
        ("sold > offering", df.amount_sold.gt(df.offering_amount), "review_amendment_or_terms"),
        ("offered differs from sold + remaining by > USD 1",
         (df.offering_amount - df.amount_sold - df.amount_remaining).abs().gt(1), "review_reporting"),
        ("completion > 1", df.funding_completion_rate.gt(1), "review_reporting"),
        ("nonaccredited share > 1", df.nonaccredited_investor_share.gt(1), "quality_flag"),
        ("growth < -1", df.funding_growth_rate.lt(-1), "quality_flag"),
        ("commission share > 1", df.commission_share.gt(1), "review_reporting"),
    ])
    for c in [name for name in numeric if name.endswith("_count")]:
        checks.append((f"{c} fractional", df[c].replace([np.inf, -np.inf], np.nan).mod(1).gt(0), "quality_flag"))
    for role in ["executive_count", "director_count", "promoter_count"]:
        checks.append((f"{role} > related_person_count", df[role].gt(df.related_person_count), "quality_flag"))
    out.table("financial_consistency_checks", pd.DataFrame([(name, int(mask.sum()), classification)
              for name, mask, classification in checks], columns=["check", "rows", "interpretation"]))
    return {name: int(mask.sum()) for name, mask, _ in checks}


def distribution_figures(df, dev, numeric, out):
    for name in numeric:
        if name in FLAGS:
            continue
        raw = df[name].replace([np.inf, -np.inf], np.nan).dropna()
        if raw.empty:
            continue
        sample = dev[[name, TARGET]].replace([np.inf, -np.inf], np.nan).dropna()
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
        low, high = raw.quantile([.01, .99])
        central = raw[raw.between(low, high)]
        axes[0].hist(central, bins=30, color="#287d8e")
        axes[0].set(title="Brut · entre P1 et P99", xlabel=name, ylabel="Observations")
        if name in FINANCIAL and raw.min() >= 0 and high > 0:
            axes[1].hist(np.log1p(raw), bins=30, color="#287d8e")
            axes[1].set(title="Distribution complète", xlabel="log(1 + valeur)")
        else:
            axes[1].boxplot(raw, showfliers=False, orientation="horizontal")
            axes[1].set(title="Boîte globale · sans points extrêmes", xlabel=name, yticks=[])
        groups = [sample.loc[sample[TARGET].eq(label), name] for label in [0, 1]]
        axes[2].boxplot(groups, showfliers=False, orientation="horizontal")
        axes[2].set(title="Développement · par classe", xlabel=name, yticks=[1, 2], yticklabels=["0", "1"])
        fig.tight_layout()
        out.figure(f"distribution_{name}", fig)


def rates(frame, group):
    data = frame.assign(group=group.astype("string").fillna("[manquant]"))
    grouped = data.groupby("group", sort=False)
    result = grouped[TARGET].agg(observations="size", positives="sum", rate="mean")
    if isinstance(group.dtype, pd.CategoricalDtype):
        ordered = group.cat.categories.astype("string").tolist() + ["[manquant]"]
        result = result.reindex([value for value in ordered if value in result.index])
    result["negatives"] = result.observations - result.positives
    # Sandwich variance of the mean with a firm as the independent unit.
    pairs = data.groupby(["group", "cik"], dropna=False)[TARGET].agg(["sum", "size"])
    residual = pairs["sum"] - pairs["size"] * pairs.index.get_level_values("group").map(result.rate)
    variance = residual.pow(2).groupby(level="group").sum()
    firms = pairs.groupby(level="group").size()
    se = np.sqrt(variance * firms / (firms - 1)) / result.observations
    valid = firms.ge(30) & result.positives.ge(5) & result.negatives.ge(5)
    result["companies"] = firms
    result["lower_95"] = (result.rate - 1.96 * se).clip(0, 1).where(valid)
    result["upper_95"] = (result.rate + 1.96 * se).clip(0, 1).where(valid)
    return result.reset_index()


def relationships(dev, numeric, out):
    rows, category_rates, finance_rates = [], [], []
    for name in [*CATEGORIES, *numeric]:
        y = dev[TARGET]
        series = dev[name]
        row = {"feature": name, "observed_n": series.notna().sum()}
        if name in CATEGORIES + FLAGS:
            groups = series.astype("string").fillna("[manquant]")
            category_rates.append(rates(dev, groups).assign(feature=name))
            contingency = pd.crosstab(groups, y)
            row["mutual_information_nats"] = mutual_info_score(groups, y)
            row["mi_method"] = "empirique, manquants distincts"
            if contingency.shape[0] > 1:
                chi, p, _, expected = stats.chi2_contingency(contingency, correction=False)
                row["cramers_v"] = np.sqrt(chi / len(series))
                if expected.min() >= 1 and (expected >= 5).mean() >= .8:
                    row.update(test="Chi² nominal (dépôts supposés indépendants)", p_nominal=p)
        else:
            series = series.replace([np.inf, -np.inf], np.nan)
            valid = series.notna()
            x = series[valid].astype(float)
            labels = y[valid]
            zero, one = x[labels.eq(0)], x[labels.eq(1)]
            row.update(mean_0=zero.mean(), mean_1=one.mean(), median_0=zero.median(), median_1=one.median(),
                       n_0=len(zero), n_1=len(one))
            if x.nunique() > 1 and min(len(zero), len(one)) > 1:
                row["point_biserial"] = stats.pointbiserialr(labels, x).statistic
                u = stats.mannwhitneyu(one, zero, alternative="two-sided")
                row["rank_biserial"] = 2 * u.statistic / (len(one) * len(zero)) - 1
                # Test de différence de moyennes, ajusté pour les répétitions de CIK.
                n = labels.value_counts()
                residual = x - labels.map({0: zero.mean(), 1: one.mean()})
                influence = residual * np.where(labels.eq(1), 1 / n[1], -1 / n[0])
                by_company = influence.groupby(dev.loc[valid, "cik"], dropna=False).sum()
                clusters = len(by_company)
                if clusters > 1:
                    se = np.sqrt(by_company.pow(2).sum() * clusters / (clusters - 1))
                    if se > 0:
                        row.update(test="Contraste de moyennes, variance groupée par CIK",
                                   p_nominal=2 * stats.t.sf(abs(one.mean() - zero.mean()) / se, clusters - 1))
                sample = x.sample(n=min(25000, len(x)), random_state=2026)
                discrete = x.nunique() <= 30 and np.allclose(x, np.round(x))
                observed_mi = mutual_info_classif(sample.to_numpy().reshape(-1, 1), y.loc[sample.index],
                                                  discrete_features=discrete, random_state=2026)[0]
                if not discrete:
                    row["mutual_information_nats"] = observed_mi * valid.mean() + mutual_info_score(valid, y)
                    row["mi_method"] = "kNN conditionnel (max. 25 000 observées) + indicateur de manque"
                else:
                    row["mutual_information_nats"] = mutual_info_score(series.astype("string").fillna("[manquant]"), y)
                    row["mi_method"] = "empirique discret, manquants distincts"
            else:
                row["mutual_information_nats"] = mutual_info_score(valid, y)
                row["mi_method"] = "indicateur de manque"
        rows.append(row)
        if name in FINANCIAL:
            if name == "previous_round_count":
                bins = pd.cut(series, [-1, 0, 1, 2, 4, 9, np.inf], labels=["0", "1", "2", "3–4", "5–9", "10+"])
            else:
                bins = pd.qcut(series, 10, duplicates="drop") if series.nunique() > 10 else series
            finance_rates.append(rates(dev, bins).assign(feature=name))
    results = pd.DataFrame(rows)
    p = results.p_nominal.dropna().sort_values()
    adjusted = np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)).clip(0, 1)
    results["p_holm"] = pd.Series(adjusted, index=p.index)
    out.table("feature_target_relationships", results)
    categories = pd.concat(category_rates, ignore_index=True)
    out.table("categorical_target_rates", categories)
    financial = pd.concat(finance_rates, ignore_index=True)
    out.table("financial_target_rates", financial)
    for name in ["amount_sold", "previous_round_count", "funding_completion_rate", "funding_growth_rate",
                 "investor_count", "company_age", "days_since_last_round", "director_count", "industry"]:
        data = (categories if name == "industry" else financial).query("feature == @name")
        if name == "industry":
            data = data.nlargest(12, "observations")
        fig, ax = plt.subplots(figsize=(10, max(4, len(data) * .25)))
        position = np.arange(len(data))
        ax.scatter(data.rate * 100, position, color="#287d8e")
        intervals = data.lower_95.notna()
        ax.hlines(position[intervals], data.lower_95[intervals] * 100, data.upper_95[intervals] * 100, color="#287d8e")
        ax.axvline(dev[TARGET].mean() * 100, color="#666666", linestyle="--", linewidth=1)
        ax.set(yticks=position, yticklabels=[f"{g}  (n={n:,})" for g, n in zip(data.group, data.observations)],
               xlabel="Nouveau dépôt éligible à 24 mois (%)", title=name)
        ax.invert_yaxis()
        out.figure(f"target_by_{name}", fig)
    return results, financial, categories


def correlations(dev, numeric, out):
    clean = dev[numeric].replace([np.inf, -np.inf], np.nan).astype(float)
    clean = clean.loc[:, clean.nunique().gt(1)]
    pairs = []
    for method in ["pearson", "spearman"]:
        matrix = clean.corr(method=method, min_periods=30)
        out.table(f"correlation_{method}", matrix.rename_axis("feature").reset_index())
        for i, a in enumerate(matrix):
            for b in matrix.columns[i + 1:]:
                value = matrix.loc[a, b]
                pairs.append([method, a, b, value, abs(value), (clean[a].notna() & clean[b].notna()).sum()])
        fig, ax = plt.subplots(figsize=(13, 12))
        sns.heatmap(matrix, vmin=-1, vmax=1, cmap="vlag", ax=ax, square=True)
        ax.set_title(f"Corrélations de {method.title()} · développement")
        ax.tick_params(labelsize=8)
        out.figure(f"correlation_{method}", fig)
    ranking = pd.DataFrame(pairs, columns=["method", "feature_a", "feature_b", "correlation", "absolute", "paired_n"])
    ranking = ranking.sort_values("absolute", ascending=False)
    out.table("correlation_analysis", ranking)
    return ranking


def time_analysis(df, dev, split, out):
    years = df.filing_date.dt.year
    yearly = df.groupby(years).agg(observations=("cik", "size"), companies=("cik", "nunique"),
                                   amount_sold_sum=("amount_sold", "sum"), median_amount_sold=("amount_sold", "median"),
                                   median_investors=("investor_count", "median")).rename_axis("year")
    out.table("temporal_analysis", yearly.reset_index())
    sizes = []
    for name in ["train", "validation", "purge", "test", "ineligible"]:
        rows = df.loc[split.eq(name)]
        sizes.append([name, len(rows), rows.cik.nunique(), rows.filing_date.min(), rows.filing_date.max(),
                      (rows.filing_date + pd.DateOffset(months=24)).max()])
    out.table("temporal_split", pd.DataFrame(sizes, columns=["period", "observations", "companies", "min_date",
                                                              "max_date", "latest_label_end"]))
    overlaps = []
    for before, after in [("train", "validation"), ("train", "test"), ("validation", "test"), ("train+validation", "test")]:
        old = set(df.loc[split.isin(before.split("+")), "cik"].dropna())
        new = df.loc[split.eq(after), "cik"].dropna()
        overlaps.append([before, after, len(set(new) & old), len(set(new) - old),
                         new.isin(old).sum(), (~new.isin(old)).sum()])
    conditional = []
    for feature in ["industry", "previous_round_count", "entity_type"]:
        groups = dev[feature] if feature != "previous_round_count" else pd.cut(
            dev[feature], [-1, 0, 1, 3, np.inf], labels=["0", "1", "2–3", "4+"])
        for period in ["train", "validation"]:
            mask = split.loc[dev.index].eq(period)
            conditional.append(rates(dev.loc[mask], groups.loc[mask]).assign(feature=feature, period=period))
    out.table("conditional_rates_by_period", pd.concat(conditional, ignore_index=True))
    out.table("company_overlap", pd.DataFrame(overlaps, columns=["before", "after", "known_companies",
                          "new_companies", "known_company_rows", "new_company_rows"]))
    target_tables = {}
    for freq in ["Y", "Q"]:
        target_tables[freq] = rates(dev, dev.filing_date.dt.to_period(freq)).sort_values("group")
        out.table(f"target_by_{'year' if freq == 'Y' else 'quarter'}", target_tables[freq])
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), constrained_layout=True, sharex=True)
    for ax, col, label in zip(axes, ["observations", "amount_sold_sum", "median_investors"],
                             ["Dépôts", "Montants vendus (Md USD nominaux)", "Nombre médian d’investisseurs"]):
        ax.plot(yearly.index, yearly[col] / (1e9 if col == "amount_sold_sum" else 1), marker="o")
        ax.set_ylabel(label)
    by_year = target_tables["Y"]
    axes[3].scatter(by_year.group.astype(int), by_year.rate * 100)
    axes[3].set(xlabel="Année de dépôt", ylabel="Cible (%) · développement")
    out.figure("temporal_trends", fig)
    drift = []
    for name in [c for c in DEFINITIONS if c not in IDENTIFIERS + [TARGET]]:
        reference = df.loc[split.eq("train"), name]
        if name in CATEGORIES + FLAGS:
            bucket = df[name].astype("string").fillna("[manquant]")
        else:
            prior = reference.replace([np.inf, -np.inf], np.nan).dropna()
            edges = np.unique(prior.quantile(np.linspace(0, 1, 11)))[1:-1] if len(prior) else []
            bucket = pd.cut(df[name], [-np.inf, *edges, np.inf], include_lowest=True).astype("string").fillna("[manquant]")
        base = bucket.loc[split.eq("train")].value_counts(normalize=True)
        for year, sample in bucket.groupby(years):
            current = sample.value_counts(normalize=True)
            probabilities = pd.concat([base, current], axis=1).fillna(0)
            distance = .5 * (probabilities.iloc[:, 0] - probabilities.iloc[:, 1]).abs().sum()
            drift.append([name, year, len(sample), distance])
    repeat_quarters = df.filing_date.dt.to_period("Q").groupby(df.cik).nunique()
    repeat_years = years.groupby(df.cik).nunique()
    out.table("company_period_counts", pd.concat([repeat_quarters.rename("quarters"), repeat_years.rename("years")],
                                                 axis=1).reset_index())
    drift_frame = pd.DataFrame(drift, columns=["feature", "year", "n", "total_variation_vs_train"])
    out.table("feature_drift", drift_frame)
    return sizes, overlaps, int(df.groupby("cik").filing_date.nunique().gt(1).sum()), yearly, by_year, drift_frame


def compare(name, actual, expected):
    matches = np.isclose(actual.astype(float), expected.astype(float), equal_nan=True, atol=2e-5, rtol=1e-7)
    return [name, len(matches), int(matches.sum()), int((~matches).sum())], matches


def audit(df, dev, summary, out):
    from research.data_preparation.prepare_sec_form_d import yes, no
    merged_path = SEC / "output" / "sec_filings_merged.csv.gz"
    manifest_path = SEC / "output" / "archive_manifest.csv"
    merged_cols = """ACCESSIONNUMBER CIK FILE_NUM FILING_DATE SALE_DATE SOURCE_QUARTER SUBMISSIONTYPE ISAMENDMENT
    PREVIOUSACCESSIONNUMBER ISEQUITYTYPE IS40ACT ISPOOLEDINVESTMENTFUNDTYPE INDUSTRYGROUPTYPE INVESTMENTFUNDTYPE
    TOTALAMOUNTSOLD TOTALOFFERINGAMOUNT TOTALREMAINING SALESCOMM_DOLLARAMOUNT FINDERSFEE_DOLLARAMOUNT
    YEAROFINC_VALUE_ENTERED HASNONACCREDITEDINVESTORS NUMBERNONACCREDITEDINVESTORS ISBUSINESSCOMBINATIONTRANS YETTOOCCUR""".split()
    raw = pd.read_csv(merged_path, usecols=merged_cols, dtype={c: "string" for c in merged_cols[:3]})
    raw["day"] = pd.to_datetime(raw.FILING_DATE, format="mixed", errors="coerce").dt.normalize()
    raw["cik"] = raw.CIK.str.strip().str.lstrip("0")
    raw["file"] = raw.FILE_NUM.str.strip().replace("", pd.NA)
    raw["sold"] = pd.to_numeric(raw.TOTALAMOUNTSOLD, errors="coerce")
    quarters = pd.period_range(pd.Timestamp(summary["coverage_start"]),
                               pd.Timestamp(summary["conservative_coverage_end"]), freq="Q")
    manifest = pd.read_csv(manifest_path).set_index("quarter") if manifest_path.exists() else None
    counts = raw.SOURCE_QUARTER.value_counts()
    coverage = []
    for quarter in quarters:
        key = str(quarter).lower()
        path = SEC / "raw" / f"{key}.zip"
        recorded = (int(manifest.loc[key, "rows"]) if manifest is not None and key in manifest.index else np.nan)
        coverage.append([key, path.exists(), zipfile.is_zipfile(path), int(counts.get(key, 0)), recorded])
    coverage = pd.DataFrame(coverage, columns=["quarter", "zip_exists", "zip_signature_valid", "merged_rows", "manifest_rows"])
    out.table("archive_coverage", coverage)
    initial = raw.SUBMISSIONTYPE.astype("string").str.strip().str.upper().eq("D").fillna(False) & no(raw.ISAMENDMENT)
    industry = raw.INDUSTRYGROUPTYPE.astype("string").str.strip().str.lower()
    fund = (industry.str.contains("pooled investment|investment fund", regex=True, na=False)
            | yes(raw.ISPOOLEDINVESTMENTFUNDTYPE) | yes(raw.IS40ACT)
            | raw.INVESTMENTFUNDTYPE.astype("string").str.strip().str.lower().isin(
                ["hedge fund", "private equity fund", "venture capital fund", "other investment fund"]))
    eligible = raw.loc[initial & yes(raw.ISEQUITYTYPE) & ~fund & industry.notna()
                       & raw.cik.notna() & raw.day.notna() & raw.sold.gt(0)].copy()
    provisional_positive_count = len(eligible)
    sale = pd.to_datetime(eligible.SALE_DATE, format="mixed", errors="coerce").dt.normalize()
    eligible = eligible.loc[no(eligible.ISBUSINESSCOMBINATIONTRANS) & ~yes(eligible.YETTOOCCUR)
                            & sale.le(eligible.day)
                            & eligible.day.le(summary["conservative_coverage_end"])].copy()
    eligible = eligible.sort_values(["cik", "FILING_DATE", "ACCESSIONNUMBER"])
    duplicate_offer = eligible.file.notna() & eligible.duplicated(["cik", "file"], keep="first")
    events = eligible.loc[~duplicate_offer].copy()
    single_event_day = ~events.duplicated(["cik", "day"], keep=False)
    date_window = events.day.between(summary["eligible_from"], summary["last_eligible_date"])
    expected_ml = events.loc[single_event_day & date_window, "ACCESSIONNUMBER"]
    linked = df[IDENTIFIERS].merge(raw, left_on="accession_number", right_on="ACCESSIONNUMBER",
                                  how="left", validate="one_to_one")
    linked.index = df.index
    linked_ok = linked.ACCESSIONNUMBER.notna()
    audit_counts = {
        "declarations_sans_correspondance": int((~linked_ok).sum()),
        "ecarts_cik": int((linked_ok & linked.cik_y.ne(df.cik)).sum()),
        "ecarts_file_number": int((linked_ok & linked.file.fillna("").ne(df.file_number.str.strip().fillna(""))).sum()),
        "ecarts_jour_depot": int((linked_ok & linked.day.ne(df.filing_date)).sum()),
        "declarations_non_initiales": int((linked_ok & ~(
            linked.SUBMISSIONTYPE.astype("string").str.upper().eq("D") & no(linked.ISAMENDMENT))).sum()),
        "accession_precedente_renseignee": int(linked.PREVIOUSACCESSIONNUMBER.notna().sum()),
        "montants_vendus_nuls_ou_negatifs": int(linked.sold.le(0).sum()),
        "montants_vendus_source_manquants": int(linked.sold.isna().sum()),
        "dossiers_manquants_dans_les_candidats": int(eligible.file.isna().sum()),
        "candidats_positifs_crible_initial": provisional_positive_count,
        "candidats_positifs_apres_filtres_complementaires": len(eligible),
        "candidats_positifs_selon_resume": summary["positive_new_equity_filings_before_dedup"],
        "evenements_distincts_selon_resume": summary["distinct_observed_offerings"],
        "delai_historique_nul_dans_le_csv": int(df.days_since_last_round.eq(0).sum()),
        "repetitions_cik_file_number": int(duplicate_offer.sum()),
        "evenements_distincts_hypothese": len(events),
        "evenements_dans_la_fenetre_ml_avant_exclusion_intra_journaliere": int(date_window.sum()),
        "evenements_ecartes_dans_la_fenetre_pour_jour_ambigu": int((date_window & ~single_event_day).sum()),
        "lignes_attendues_apres_filtres": len(expected_ml),
        "accessions_attendues_absentes_du_csv": int((~expected_ml.isin(df.accession_number)).sum()),
        "accessions_du_csv_hors_cohorte_attendue": int((~df.accession_number.isin(expected_ml)).sum()),
        "dossiers_ml_hors_evenements_hypothese": int((~df.accession_number.isin(events.ACCESSIONNUMBER)).sum()),
        "lignes_apres_date_eligible": int(df.filing_date.gt(summary["last_eligible_date"]).sum()),
        "lignes_avant_amorce_historique": int(df.filing_date.lt(summary["eligible_from"]).sum()),
        "trimestres_zip_absent_ou_invalide": int((~coverage.zip_signature_valid).sum()),
        "trimestres_sans_declaration_fusionnee": int(coverage.merged_rows.eq(0).sum()),
        "ecarts_manifest_merge": int(coverage.manifest_rows.ne(coverage.merged_rows).sum()) if manifest is not None else None,
    }
    comparisons = []
    for field, source in [("amount_sold", "sold"), ("offering_amount", "TOTALOFFERINGAMOUNT"),
                          ("amount_remaining", "TOTALREMAINING"), ("sales_commission", "SALESCOMM_DOLLARAMOUNT"),
                          ("finders_fee", "FINDERSFEE_DOLLARAMOUNT")]:
        result, _ = compare(field + " vs dépôt original", df[field], pd.to_numeric(linked[source], errors="coerce"))
        comparisons.append(result)
    for field, expected in {
        "funding_completion_rate": df.amount_sold / df.offering_amount.where(df.offering_amount.gt(0)),
        "average_investment": df.amount_sold / df.investor_count.where(df.investor_count.gt(0)),
        "nonaccredited_investor_share": df.nonaccredited_investor_count / df.investor_count.where(df.investor_count.gt(0)),
        "commission_share": df.sales_commission / df.amount_sold,
        "commission_share avec finders_fee": (df.sales_commission + df.finders_fee) / df.amount_sold,
        "offering_amount_unavailable": df.offering_amount.isna().astype(int),
        "log_amount_sold": np.log1p(df.amount_sold.where(df.amount_sold.ge(0))),
        "log_offering_amount": np.log1p(df.offering_amount.where(df.offering_amount.ge(0))),
    }.items():
        result, _ = compare(field, df[field.split(" avec")[0]], expected)
        comparisons.append(result)
    # L'historique et les cibles sont reconstruits dans des cadres isolés.
    # La cible du test et celle des lignes purgées ne sont jamais comparées.
    observations = df[["cik", "filing_date"]].copy()
    observations["latest"] = observations.filing_date + pd.DateOffset(months=24)
    observations["fixed_latest"] = observations.filing_date + pd.Timedelta(days=730)
    # Composite integer keys preserve chronological order within each issuer.
    company_codes, _ = pd.factorize(pd.concat([events.cik, observations.cik], ignore_index=True))
    event_code, observation_code = np.split(company_codes, [len(events)])
    event_days = events.day.to_numpy(dtype="datetime64[D]").astype("int64")
    current = observations.filing_date.to_numpy(dtype="datetime64[D]").astype("int64")
    stride = 1_000_000
    order = np.argsort(event_code * stride + event_days, kind="stable")
    days = event_days[order]
    codes = event_code[order]
    amounts = events.sold.to_numpy(float)[order]
    keys = codes * stride + days
    current_key = observation_code * stride + current
    first = np.searchsorted(codes, observation_code)
    before = np.searchsorted(keys, current_key, side="left")
    after = np.searchsorted(keys, current_key, side="right")
    count = before - first
    prev_idx = (before - 1).clip(0, len(days) - 1)
    first_idx = first.clip(0, len(days) - 1)
    next_idx = after.clip(0, len(days) - 1)
    has_next = (after < len(days)) & (codes[next_idx] == observation_code)
    previous_day_first = np.searchsorted(keys, keys[prev_idx], side="left")
    ambiguous_previous_day = pd.Series((count > 0) & (before - previous_day_first > 1), index=df.index)
    previous = np.where((count > 0) & ~ambiguous_previous_day, amounts[prev_idx], np.nan)
    audit_counts["lignes_avec_plusieurs_operations_le_dernier_jour_anterieur"] = int(ambiguous_previous_day.sum())
    audit_counts["lignes_avec_plusieurs_operations_le_jour_courant"] = int((after - before > 1).sum())
    cumulative = np.r_[0, events.sold.to_numpy(float)[order].astype(np.longdouble).cumsum()]
    total = (cumulative[before] - cumulative[first]).astype(float)
    mean = np.divide(total, count, out=np.full(len(total), np.nan), where=count > 0)
    reconstructed = pd.DataFrame(dict(zip(HISTORY + ["calendar_target", "730_day_target", "same_day_events"], [
        count, total, mean, previous,
        np.where(count > 0, current - days[prev_idx], np.nan),
        np.where(count > 0, current - days[first_idx], 0),
        df.amount_sold.to_numpy() / previous - 1,
        has_next & (days[next_idx] <= observations.latest.to_numpy(dtype="datetime64[D]").astype("int64")),
        has_next & (days[next_idx] <= observations.fixed_latest.to_numpy(dtype="datetime64[D]").astype("int64")),
        after - before,
    ])), index=df.index)
    for col in HISTORY:
        result, _ = compare(col, df[col], reconstructed[col])
        comparisons.append(result)
    for col in ["calendar_target", "730_day_target"]:
        result, _ = compare(col, dev[TARGET], reconstructed.loc[dev.index, col])
        comparisons.append(result)
    checks = pd.DataFrame(comparisons, columns=["check", "n", "matches", "mismatches"])
    out.table("leakage_reconstruction_checks", checks)
    out.table("leakage_audit_counts", pd.DataFrame(audit_counts.items(), columns=["check", "count"]))
    trace_ids = list(dev.groupby("cik").size().loc[lambda x: x.ge(3)].head(5).index)
    same_day_ids = dev.loc[reconstructed.loc[dev.index, "same_day_events"].gt(1), "cik"].drop_duplicates().head(3)
    trace_ids = list(dict.fromkeys([*trace_ids, *same_day_ids]))
    trace = dev.loc[dev.cik.isin(trace_ids), [*IDENTIFIERS, "amount_sold", *HISTORY, TARGET]]
    out.table("manual_audit_ml_trace", trace.join(reconstructed.add_suffix("_reconstructed")))
    out.table("manual_audit_sec_trace", events.loc[events.cik.isin(trace_ids),
              ["cik", "day", "ACCESSIONNUMBER", "file", "sold", "SUBMISSIONTYPE", "ISAMENDMENT"]])
    return audit_counts, checks, bool(manifest is not None), ambiguous_previous_day


def feature_assessment(dev, dictionary, missing, associations, ranking, audit_checks, out):
    candidates = dictionary.query("role == 'candidate'").drop(columns=["cardinality"])
    candidates["cardinality"] = candidates.feature.map(dev.nunique())
    candidates = candidates.merge(missing[["feature", "missing_rate"]], on="feature")
    candidates = candidates.merge(associations[["feature", "mutual_information_nats", "point_biserial",
                                                "rank_biserial", "cramers_v", "p_holm"]], on="feature")
    strong = ranking.query("absolute >= .85 and paired_n >= 100")
    records = []
    for row in candidates.itertuples(index=False):
        name = row.feature
        correlated = set(strong.loc[strong.feature_a.eq(name), "feature_b"]) | set(strong.loc[strong.feature_b.eq(name), "feature_a"])
        partners = ", ".join(sorted(correlated))
        risk = ("Historique : ordre intra-journalier et identité des opérations à vérifier" if name in HISTORY else
                "Proxy temporel : dérive et régime de déclaration" if name in {"filing_year", "filing_month"} else
                "Disponibilité présumée au dépôt, à confirmer dans le pipeline source")
        tested = audit_checks.loc[audit_checks.check.eq(name)]
        if len(tested):
            risk += f" ({int(tested.mismatches.iloc[0]):,} écarts à la formule auditée)"
        status, action = treatment(name, dev[name].isna().mean(), row.cardinality, partners)
        records.append([partners, risk, row.definition, action, status])
    candidates[["redundancy_abs_r_ge_085", "leakage_risk", "financial_relevance", "recommendation", "status"]] = records
    out.table("feature_assessment", candidates)


def write_reports(df, dev, counts, duplicates, missing, checks, rates_fin, categories, time, ranking,
                  audit_counts, audit_checks, manifest_present, summary, out):
    sizes, overlaps, multi, yearly, yearly_target, drift = time
    recent_drift = drift.loc[drift.year.eq(df.filing_date.dt.year.max()) & ~drift.feature.isin(["filing_year", "filing_month"])]
    drift_text = ", ".join(f"{r.feature} ({r.total_variation_vs_train:.2f})"
                           for r in recent_drift.nlargest(4, "total_variation_vs_train").itertuples())
    # Inventory totals are copied from the supplied summary, not recomputed from test labels.
    out.table("target_distribution", pd.DataFrame([
        {"scope": "published_full_inventory", "class": y, "n": summary[k], "fraction": summary[k] / summary["ml_rows"]}
        for y, k in [(0, "negatives"), (1, "positives")]] + [
        {"scope": "development", "class": y, "n": int(dev[TARGET].eq(y).sum()), "fraction": dev[TARGET].eq(y).mean()}
        for y in [0, 1]]))
    positive = dev[TARGET].mean()
    baseline = pd.DataFrame([{"scope": "development", "predicted_class": 0, "accuracy": 1 - positive,
                              "balanced_accuracy": .5, "recall_1": 0, "precision_1_zero_division": 0,
                              "f1_1": 0, "roc_auc_constant_score": .5, "average_precision": positive,
                              "tn": int(dev[TARGET].eq(0).sum()), "fn": int(dev[TARGET].eq(1).sum()), "tp": 0, "fp": 0}])
    inventory_rate = summary["positives"] / summary["ml_rows"]
    inventory = baseline.assign(scope="published_full_inventory", accuracy=1 - inventory_rate,
                                average_precision=inventory_rate, tn=summary["negatives"], fn=summary["positives"])
    out.table("majority_baseline", pd.concat([baseline, inventory], ignore_index=True))
    finance_lines = []
    for name in FINANCIAL + ["industry"]:
        subsets = categories if name == "industry" else rates_fin
        groups = subsets.query("feature == @name and observations >= 100")
        groups = groups.loc[groups.group.ne("[manquant]")]
        if len(groups) < 2:
            continue
        a, b = groups.loc[groups.rate.idxmin()], groups.loc[groups.rate.idxmax()]
        finance_lines.append(f"- `{name}` évolue entre **{a.rate:.1%}** ({a.group}, n={a.observations:,}) et "
                             f"**{b.rate:.1%}** ({b.group}, n={b.observations:,}) parmi les groupes d’au moins 100 dépôts.")
    redundancy = [f"- {a} et {b} · {method} r={value:.3f}, n={n:,}"
                  for method, a, b, value, _, n in ranking.query("paired_n >= 100").head(10).itertuples(index=False, name=None)]
    missing_bullets = [f"- `{r.feature}` · {r.missing_rate:.1%} manquant, dont {r.structural_missing:,} lignes non applicables selon les règles contrôlées."
                       for r in missing.head(7).itertuples()]
    split_lines = [f"- **{name}** · {len_} dépôts, {firms} CIK" +
                   (f", du {start.date()} au {end.date()}, dernière cible arrivée à échéance le {last.date()}." if len_ else ".")
                   for name, len_, firms, start, end, last in sizes]
    biggest = {name: df[name].max() for name in ["amount_sold", "offering_amount"]}
    top_year = yearly.amount_sold_sum.idxmax()
    low_year, high_year = yearly_target.loc[yearly_target.rate.idxmin()], yearly_target.loc[yearly_target.rate.idxmax()]
    out.report("eda_report", f"""# Analyse exploratoire des financements SEC Form D

Le CSV contient **{len(df):,} dépôts**, **{df.shape[1]} colonnes**, **44 variables candidates** et **{len(counts):,} CIK** entre le {df.filing_date.min().date()} et le {df.filing_date.max().date()}. {int(counts.eq(1).sum()):,} émetteurs ne figurent qu’une fois et {multi:,} sont observés à plusieurs dates. La médiane est de {counts.median():.0f} dépôt par CIK et le maximum de {counts.max():,}. Les contrôles comptent {duplicates[2][1]:,} lignes avec accession dupliquée et {duplicates[4][1]:,} lignes partageant CIK et jour.

L’inventaire fourni dénombre {summary['positives']:,} positifs et {summary['negatives']:,} négatifs, soit {summary['negatives']/summary['positives']:.2f} négatifs par positif. Les analyses supervisées portent sur {len(dev):,} observations du train et de la validation, avec {positive:.2%} de positifs. Un classifieur constant à 0 y atteint {1-positive:.2%} d’accuracy, 50 % de balanced accuracy et 0 % de rappel positif.

## Données manquantes et extrêmes

{chr(10).join(missing_bullets)}

Les absences résiduelles peuvent mélanger non-déclaration, dénominateur inconnu et champs inapplicables. Le refus explicite de divulguer les revenus reste une catégorie. Examiner les taux par année et par classe avant de fixer un traitement sur train.

Le montant vendu maximal observé est de {biggest['amount_sold']:,.0f} USD et le montant offert maximal de {biggest['offering_amount']:,.0f} USD. Les contrôles signalent {checks['sold > offering']:,} ventes supérieures au montant offert et {checks['nonaccredited > total investors']:,} cas avec davantage d’investisseurs non accrédités que d’investisseurs au total. Une borne IQR ou un dépassement de P99 déclenche une vérification. Les incohérences sont consignées séparément et aucune ligne n’est retirée.

## Associations financières

{chr(10).join(finance_lines)}

La fréquence des dépôts antérieurs et le délai depuis le dernier dépôt décrivent le rythme de retour au Form D. Les taux par secteur et par profil de gouvernance peuvent refléter des différences de structure juridique, de taille ou de pratique déclarative. La variation par montant vendu est non monotone sur les groupes observés.

Ces écarts comparent des cohortes de dépôts dont le secteur, la taille, la période et l’historique observé peuvent différer. Les valeurs aux extrémités résument les groupes, sans supposer une progression monotone. Les taux et leurs effectifs complets se trouvent dans les tableaux. Les intervalles à 95 % utilisent une variance groupée par CIK, avec au moins 30 CIK et 5 observations de chaque classe. Le contraste numérique utilise la même unité de regroupement. Les p-valeurs du Chi² restent indicatives car les dépôts d’un CIK peuvent être dépendants. La correction de Holm porte sur les tests calculables. Les tailles d’effet et les taux documentent des associations descriptives. Les modalités rares peuvent gonfler la MI empirique. Les estimateurs discrets et continus ont des biais différents.

## Redondances

{chr(10).join(redundancy)}

Les montants bruts et leurs logarithmes représentent la même information. Les ratios réutilisent souvent un montant ou un effectif, même lorsque leur corrélation marginale est modérée. Comparer ces représentations sur les fenêtres chronologiques de développement avant toute sélection.

## Temps et protocole de validation

{chr(10).join(split_lines)}

Le plus fort total nominal vendu est observé en {top_year} ({yearly.loc[top_year, 'amount_sold_sum']/1e9:,.1f} milliards USD). Le taux annuel sur les périodes explorées varie de {low_year.rate:.1%} en {low_year.group} à {high_year.rate:.1%} en {high_year.group}. Les variations peuvent refléter la composition des cohortes, les cycles de financement et les pratiques de dépôt. Ces données seules ne permettent pas d’en isoler les effets. Les années d’extrémité peuvent être partielles.

La dérive des entrées est mesurée par la distance de variation totale face au train, avec seuils de classes numériques fixés sur train. En {recent_drift.year.max()}, les plus grands écarts hors variables calendaires concernent {drift_text}. Un changement de taux global renseigne sur la prévalence. Le tableau des taux conditionnels compare le train et la validation par secteur, forme juridique et historique. Une variation au sein d’une cohorte peut encore refléter sa composition. Le test devra être ouvert après gel du pipeline.

Le test compte {overlaps[-1][2]:,} entreprises déjà présentes en train ou validation et {overlaps[-1][3]:,} nouvelles pour ces jeux. Rapporter ultérieurement les deux sous-groupes. Un CIK nouveau pour l’apprentissage peut disposer de dépôts SEC antérieurs. Généraliser à une entreprise sans historique observé pose un problème différent.

Les dates seuils sont le 1er janvier 2020 et le 1er janvier 2024. Les cibles du train doivent arriver à échéance strictement avant la validation et celles de la validation strictement avant le test. Les dates des lignes purgées et du test ne servent qu’à la couverture et à la description des entrées. Le total des classes sur le corpus provient de l’inventaire déjà publié.

- [Audit de fuite temporelle](data_leakage_report.md)
- [Évaluation des variables](tables/feature_assessment.csv)
- [Évolution temporelle](figures/temporal_trends.png)
""")
    audit_lines = [f"- {key.replace('_', ' ')} · {value}" for key, value in audit_counts.items()]
    comparison_lines = [f"- {r.check} · {r.matches:,} concordances sur {r.n:,}, {r.mismatches:,} écarts."
                        for r in audit_checks.itertuples()]
    out.report("data_leakage_report", f"""# Audit de la cible et de la fuite de données

## Constat confirmé sur le code

`build_ml_dataset.py` lit le CSV compressé, l’exporte avec séparateur point-virgule et imprime les dimensions. Le producteur de ce CSV manque dans le projet examiné. `prepare_sec_form_d.py` montre la fusion à l’accession, le choix de l’émetteur principal, le comptage des personnes liées et un filtrage provisoire, avant la construction des features ML et de la cible. La logique de production ne peut donc pas être certifiée par inspection.

## Contrôles empiriques

{chr(10).join(audit_lines)}

Les trimestres sont confrontés aux ZIP locaux et aux volumes de la fusion {'et du manifeste' if manifest_present else ''}. Le contrôle ZIP vérifie la structure reconnue par Python. Il ne relit pas chaque archive ni ne mesure l’exhaustivité des déclarations SEC. La borne prudente de suivi est le {summary['conservative_coverage_end']} et la dernière date éligible déclarée est le {summary['last_eligible_date']}.

## Reconstitution indépendante

Le rejeu retient les dépôts D initiaux, explicitement non amendés, avec composante equity, hors fonds selon le crible de préparation et avec un montant vendu strictement positif. Les opérations de regroupement d’entreprises sont exclues. Une date de première vente au plus tard le jour du dépôt est exigée, avec un indicateur de vente future différent de oui. Le dépôt doit intervenir au plus tard à la borne prudente. À CIK et dossier identiques, le premier dépôt est retenu. Le rejeu reproduit les accessions du CSV en écartant les jours à plusieurs opérations pour un même CIK comme dates de prédiction. Ces opérations restent dans la chronologie qui sert à construire l’historique et la cible. L’historique exclut le jour courant. Le dernier montant et la croissance sont indéfinis si le dernier jour antérieur contient plusieurs opérations. La cible cherche le premier événement strictement après le jour courant, jusqu’à la borne calendaire inclusive. La variante à 730 jours et la règle calendaire sont évaluées sur le développement.

{chr(10).join(comparison_lines)}

La comparaison des montants avec les champs du dépôt original permet de repérer des écarts compatibles avec une mise à jour ou une transformation. Les concordances appuient la provenance au dépôt. Un numéro distinct identifie un dossier réglementaire. L’identité économique d’une levée et les regroupements entre dossiers restent à confirmer, en particulier pour les coémetteurs ou dossiers peu renseignés. Une même journée ne doit pas produire d’antériorité avec un point de prédiction défini au jour. Les résultats des sept comparaisons historiques et les traces émetteurs documentent cette hypothèse.

## Vérifications par émetteur

- **CIK 1001171, 4 septembre 2013**. Les deux opérations antérieures valent 150 000 et 50 000 USD. Leur cumul de 200 000 USD et le dernier montant de 50 000 USD correspondent au CSV. Le 22 octobre 2014 tombe dans l’horizon et la cible vaut 1.
- **CIK 1006028, 17 décembre 2013**. Quatre dossiers sont datés du 16 décembre. Le délai vaut un jour et les quatre montants contribuent au cumul. Le dernier montant et la croissance sont indéfinis. Un nouveau dépôt intervient le 19 décembre.

## Conséquences pour la modélisation

Réserver accession, CIK, dossier et date brute au chaînage, à la séparation et à l’audit. Les 44 candidates sont définies hors de ces quatre champs. Si la date de prédiction réelle précède le dépôt, les montants et la gouvernance contenus dans la déclaration ne seraient pas encore disponibles.

Avant entraînement, récupérer le producteur du CSV ou établir une construction versionnée à partir des sources fusionnées. Confirmer la clé d’opération et les conditions d’observation des négatifs. La fenêtre historique démarre en 2010, donc les premières opérations observées peuvent appartenir à des entreprises ayant déjà levé avant le début des archives.

- [Comparaisons chiffrées](tables/leakage_reconstruction_checks.csv)
- [Échantillon ML](tables/manual_audit_ml_trace.csv)
- [Événements source correspondants](tables/manual_audit_sec_trace.csv)
- [Couverture par trimestre](tables/archive_coverage.csv)
""")


def run(dataset=SEC / "ml" / "funding_ml_dataset.csv.gz", output=ROOT / "reports" / "eda"):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    df = load_dataset(dataset)
    summary = json.loads((SEC / "ml" / "ml_summary.json").read_text(encoding="utf-8"))
    split = temporal_split(df, pd.Timestamp(summary["conservative_coverage_end"]))
    dev = df.loc[split.isin(["train", "validation"])].copy()
    dates = df.filing_date + pd.DateOffset(months=24)
    assert dates[split.eq("train")].max() < pd.Timestamp("2020-01-01")
    assert dates[split.eq("validation")].max() < pd.Timestamp("2024-01-01")
    assert dates[split.eq("test")].max() <= pd.Timestamp(summary["conservative_coverage_end"])
    out = Output(output)
    audit_counts, audit_checks, manifest, ambiguous_previous_day = audit(df, dev, summary, out)
    numeric, dictionary, missing, counts, duplicates = describe(df, dev, ambiguous_previous_day, out)
    checks = outliers(df, numeric, out)
    time = time_analysis(df, dev, split, out)
    associations, financial_rates, categories = relationships(dev, numeric, out)
    ranking = correlations(dev, numeric, out)
    distribution_figures(df, dev, numeric, out)
    feature_assessment(dev, dictionary, missing, associations, ranking, audit_checks, out)
    write_reports(df, dev, counts, duplicates, missing, checks, financial_rates, categories, time, ranking,
                  audit_counts, audit_checks, manifest, summary, out)
    return out.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "eda")
    args = parser.parse_args()
    print(run(output=args.output))
