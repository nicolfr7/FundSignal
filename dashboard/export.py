"""Create a paginated, self-contained financial analysis in PDF."""
from io import BytesIO
from urllib.parse import urlparse
from xml.sax.saxutils import escape, quoteattr

import pandas as pd
from reportlab.graphics.shapes import Circle, Drawing, Line, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import CondPageBreak, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from dashboard.analyses import LOGO, PRIMARY, COMPARISON
from dashboard.labels import display, field
from dashboard.model_details import describe_value, factors, quality
from dashboard.presentation import INDEFINITE, MISSING, THRESHOLD, date_fr, time_fr, money, percentage
from dashboard.sec_forms import INITIAL

NAVY = colors.HexColor("#082B43")
GREEN = colors.HexColor("#007C66")


def report(item, explained, field_formatter=None, *, models=None):
    buffer = BytesIO()
    styles = getSampleStyleSheet()
    styles["Title"].textColor = styles["Heading2"].textColor = NAVY
    styles["Normal"].leading = 14
    styles["BodyText"].leading = 12
    document = SimpleDocTemplate(buffer, title="FundSignal — Rapport d’analyse", author="FundSignal", pagesize=A4,
                                 leftMargin=43, rightMargin=43, topMargin=66, bottomMargin=50)

    def p(value, style="Normal"):
        return Paragraph(escape(str(value)), styles[style])

    def link(url, label):
        parsed = urlparse(url or "")
        if parsed.scheme == "https" and parsed.netloc == "www.sec.gov":
            return Paragraph(f"<link href={quoteattr(url)} color='#007C66'>{escape(label)}</link>", styles["BodyText"])
        return p(label, "BodyText")

    def table(headers, rows, widths):
        values = [[p(header, "BodyText") for header in headers],
                  *[[value if isinstance(value, Paragraph) else p(value, "BodyText") for value in row] for row in rows]]
        result = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
        result.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D7E8EC")),
                                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F5F7FA"), colors.white]),
                                    ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 5),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        return result

    def frame(canvas, doc):
        if LOGO.is_file():
            canvas.drawImage(str(LOGO), 43, A4[1] - 53, width=102, height=34, preserveAspectRatio=True, anchor="w", mask="auto")
        canvas.setStrokeColor(colors.HexColor("#CEDCE2"))
        for y in (A4[1] - 56, 38):
            canvas.line(43, y, A4[0] - 43, y)
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(NAVY)
        canvas.drawString(43, 24, "FundSignal · Analyse à 24 mois")
        canvas.drawRightString(A4[0] - 43, 24, f"Page {doc.page}")

    values, inputs = item["features"], item.get("inputs") or {}
    official = inputs.get("official", inputs.get("values", {}))
    reference = date_fr(item["filing_date"])
    deadline = date_fr(pd.Timestamp(item["filing_date"]) + pd.DateOffset(months=24))
    missing = [key for key, value in values.items() if value is None]
    story = [p("Rapport d’analyse financière", "Title"), p(item["reference"], "Heading2"),
             p(f"CIK : {inputs.get('cik', 'Non disponible')} · {display(values['industry'], 'industry')} · {display(values['entity_type'], 'entity_type')}"),
             p(f"Dépôt : {reference} · Première vente : {date_fr(official.get('sale_date'))}"),
             p(f"Analyse : {time_fr(item['created'])} · Source : {'Jeu de données' if item['source'] == 'Dataset' else item['source']}"),
             p(f"Offert : {describe_value(item, 'offering_amount', values['offering_amount'])} · Vendu : {money(values['amount_sold'])}"),
             p("Résumé de la prédiction", "Heading2")]
    model_names = {PRIMARY: "XGBoost L1", COMPARISON: "XGBoost Top-20"}
    rows = []
    for key, name in model_names.items():
        score, threshold = item["scores"][key]
        rows.append([name, percentage(score), percentage(threshold), "Positive" if score >= threshold else "Négative"])
    difference = 100 * (item["scores"][PRIMARY][0] - item["scores"][COMPARISON][0])
    story += [table(["Modèle", "Score estimé", THRESHOLD, "Décision"], rows, [116, 95, 190, 96]), Spacer(1, 8),
              p(f"Écart L1 – Top-20 : {difference:+.2f} points".replace(".", ",")),
              p(f"Date de référence : {reference} · Fin de l’horizon : {deadline}"),
              p(f"Complétude avant traitement : {len(values)-len(missing)}/{len(values)} variables. Cet indicateur décrit la disponibilité des données."),
              p("Historique des financements", "Heading2")]
    timeline = sorted(inputs.get("timeline", []), key=lambda row: row["date"])
    eligible = [row for row in timeline if row["status"] == INITIAL and row["sold"] is not None]
    if eligible:
        dates = [pd.Timestamp(row["date"]).toordinal() for row in eligible]
        start, end = min(dates), max(dates)
        ceiling = max(row["sold"] for row in eligible)
        chart = Drawing(490, 112)
        chart.add(Line(25, 23, 469, 23, strokeColor=NAVY))
        chart.add(Line(25, 23, 25, 92, strokeColor=NAVY))
        for row, date in zip(eligible, dates, strict=True):
            x = 25 + 430 * ((date-start)/(end-start) if end > start else .5)
            y = 23 + 65 * row["sold"]/ceiling
            chart.add(Circle(x, y, 3.8, fillColor=NAVY if row["origin"] == "Dataset original" else GREEN,
                             strokeColor=None))
        chart.add(String(26, 96, money(ceiling, compact=True), fontSize=8, fillColor=NAVY))
        chart.add(String(25, 9, date_fr(eligible[0]["date"]), fontSize=8, fillColor=NAVY))
        if end > start:
            chart.add(String(414, 9, date_fr(eligible[-1]["date"]), fontSize=8, fillColor=NAVY))
        story += [chart, p("Montants vendus déclarés · points bleu marine : dataset original · points verts : autres données SEC.", "BodyText")]
    if timeline:
        story += [table(["Dépôt / vente", "Formulaire et classement", "Offert / vendu", "Origine / accession"],
                        [[p(f"{date_fr(row['date'])} / {date_fr(row['sale'])}", "BodyText"),
                          f"{row['form']} · {row['status']}",
                          money(row["offered"], missing=INDEFINITE if "offering_amount" in row.get("indefinite", ()) else MISSING)
                          + f" / {money(row['sold'])}",
                          link(row["url"], f"{row['origin']} · {row['accession']}")] for row in timeline],
                        [96, 123, 123, 155])]
    else:
        story.append(p("Aucune chronologie vérifiée n’est jointe à cette analyse."))

    story += [PageBreak(), p("Explicabilité des modèles", "Heading2")]
    explanations = explained if isinstance(explained, dict) else {PRIMARY: explained}
    for key, (base, margin, groups, _) in explanations.items():
        story.append(p(model_names[key], "Heading2"))
        if models:
            detail = factors(item, groups, models[key][0])
            rows = detail.head(8).iloc[:, :3].values.tolist()
        else:
            rows = [[field(name), describe_value(item, name, values.get(name)), value]
                    for name, value in groups.reindex(groups.abs().nlargest(8).index).items()]
        other = float(groups.sum() - sum(row[2] for row in rows))
        rows.append(["Autres contributions", "—", other])
        story.append(table(["Facteur", "Valeur", "Contribution (log-odds)"],
                           [[name, value, f"{contribution:+.4f}".replace(".", ",")] for name, value, contribution in rows],
                           [227, 139, 131]))
        for sense, verb in ((1, "augmente"), (-1, "diminue")):
            matching = next((row for row in rows[:-1] if row[2] * sense > 0), None)
            if matching:
                story.append(p(f"{matching[0]} ({matching[1]}) {verb} le plus la marge pour ce dossier."))
        story.append(p(f"Marge de référence {base:+.4f} · Marge reconstruite {margin:+.4f}".replace(".", ",")))
    story += [CondPageBreak(88), p("Qualité et provenance des données", "Heading2"),
              p("Les transformations sont celles des pipelines figés. Les branches utilisent la médiane apprise, le code d’absence -1 ou une catégorie manquante selon la variable. Les valeurs financières brutes ne sont jamais complétées."),
              p("Variables absentes ou non applicables : " + (", ".join(field(key) for key in missing) or "aucune"))]
    if models and missing:
        traces = {key: quality(item, models[key][0]).set_index("Code") for key in model_names}
        story.append(table(["Variable absente", "XGBoost L1", "XGBoost Top-20"],
                           [[field(key), traces[PRIMARY].at[key, "Traitement"], traces[COMPARISON].at[key, "Traitement"]]
                            for key in missing], [209, 144, 144]))
    if inputs.get("url"):
        story += [link(inputs["url"], f"Dépôt de référence · accession {inputs.get('accession_number', '')}"),
                  p(f"Récupération : {time_fr(inputs.get('retrieved'))} · {inputs.get('method', '')}")]
    if inputs.get("overrides"):
        story.append(p("Corrections déclarées : " + ", ".join(
            f"{field(key)} ({official.get(key) if official.get(key) is not None else 'absente'} → {value if value is not None else 'absente'})"
            for key, value in inputs["overrides"].items())))
    story.extend(p(warning) for warning in item["warnings"])
    story += [p("Limites scientifiques", "Heading2"),
              p("Les scores ne sont pas recalibrés. La cible couvre les nouvelles offres éligibles observables dans SEC Form D. La couverture des déclarations et la distribution des données peuvent évoluer. Les performances historiques ne garantissent pas la performance prospective. Les contributions SHAP ne démontrent pas de causalité et les log-odds ne sont pas des points de probabilité. FundSignal est un outil d’aide à la décision et ne constitue pas un conseil d’investissement.")]
    document.build(story, onFirstPage=frame, onLaterPages=frame)
    return buffer.getvalue()
