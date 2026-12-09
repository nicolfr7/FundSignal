"""Build a point-in-time SEC Form D binary-classification dataset.
Requires pandas >= 2.0, numpy. Run after prepare_sec_form_d.py.
Target: another distinct initial Form D for the same primary CIK, reporting
positive capital sold and an equity security, within 24 calendar months.
This is an observed regulatory-filing outcome, not all private fundraising.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEY = 'ACCESSIONNUMBER'
ID = ['accession_number', 'cik', 'file_number', 'filing_date']
TARGET = 'target_24m'
CAT = {
    'INDUSTRYGROUPTYPE': 'industry', 'ENTITYTYPE': 'entity_type',
    'STATEORCOUNTRY': 'state_or_country', 'JURISDICTIONOFINC': 'incorporation_jurisdiction',
    'YEAROFINC_TIMESPAN_CHOICE': 'incorporation_age_category', 'REVENUERANGE': 'revenue_range',
}
NUM = {
    'TOTALOFFERINGAMOUNT': 'offering_amount', 'TOTALAMOUNTSOLD': 'amount_sold',
    'TOTALREMAINING': 'amount_remaining', 'MINIMUMINVESTMENTACCEPTED': 'minimum_investment',
    'TOTALNUMBERALREADYINVESTED': 'investor_count', 'NUMBERNONACCREDITEDINVESTORS': 'nonaccredited_investor_count',
    'SALESCOMM_DOLLARAMOUNT': 'sales_commission', 'FINDERSFEE_DOLLARAMOUNT': 'finders_fee',
    'GROSSPROCEEDSUSED_DOLLARAMOUNT': 'proceeds_for_related_persons',
    'NUM_RELATED_PERSONS': 'related_person_count', 'NUM_EXECUTIVE_OFFICERS': 'executive_count',
    'NUM_DIRECTORS': 'director_count', 'NUM_PROMOTERS': 'promoter_count',
    'NUM_ISSUERS': 'issuer_count',
}
FLAGS = {
    'MORETHANONEYEAR': 'offering_over_one_year',
    'HASNONACCREDITEDINVESTORS': 'has_nonaccredited_investors',
    'ISDEBTTYPE': 'includes_debt', 'ISOPTIONTOACQUIRETYPE': 'includes_options',
    'ISSECURITYTOBEACQUIREDTYPE': 'includes_acquirable_securities',
    'ISOTHERTYPE': 'includes_other_securities',
}
REQUIRED = {KEY, 'CIK', 'FILE_NUM', 'FILING_DATE', 'SOURCE_QUARTER', 'SUBMISSIONTYPE',
            'ISAMENDMENT', 'ISEQUITYTYPE', 'ISPOOLEDINVESTMENTFUNDTYPE', 'IS40ACT',
            'INVESTMENTFUNDTYPE', 'ISBUSINESSCOMBINATIONTRANS', 'SALE_DATE',
            'YETTOOCCUR', 'YEAROFINC_VALUE_ENTERED', *CAT, *NUM, *FLAGS}


def clean_text(s):
    return s.astype('string').str.strip().replace('', pd.NA)


def yes(s):
    return clean_text(s).str.lower().isin(['true', 'yes', '1', 'y', 't'])


def no(s):
    return clean_text(s).str.lower().isin(['false', 'no', '0', 'n', 'f'])


def dates(s):
    return pd.to_datetime(clean_text(s), format='mixed', errors='coerce').dt.normalize()


def flag(s, blank_is_false=False):
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out.loc[yes(s)] = 1
    out.loc[no(s)] = 0
    if blank_is_false:
        out.loc[clean_text(s).isna()] = 0
    return out


def ratio(n, d):
    return n.div(d.where(d > 0)).replace([np.inf, -np.inf], np.nan)


def load(folder):
    path = folder / 'sec_filings_merged.csv.gz'
    manifest_path = folder / 'archive_manifest.csv'
    if not path.exists() or not manifest_path.exists():
        raise SystemExit('Missing merged CSV or manifest. Run prepare_sec_form_d.py first.')
    m = pd.read_csv(manifest_path, dtype={'quarter': 'string'})
    if m.empty or m['quarter'].isna().any() or m['quarter'].duplicated().any():
        raise ValueError('Invalid archive manifest.')
    q = pd.PeriodIndex(m['quarter'].str.upper(), freq='Q')
    if not q.sort_values().equals(pd.period_range(q.min(), q.max(), freq='Q')):
        raise ValueError('Missing quarters: cannot assign trustworthy negative labels.')
    # Load selected columns only, keeping identifiers as strings.
    raw = pd.read_csv(path, dtype='string', usecols=lambda c: c in REQUIRED,
                      keep_default_na=False, na_values=['', 'NULL', 'null'])
    absent = REQUIRED - set(raw)
    if absent:
        raise ValueError(f'Missing merged columns: {sorted(absent)}')
    expected = m.set_index('quarter')['rows'].astype(int).sort_index()
    actual = raw.groupby('SOURCE_QUARTER').size().sort_index()
    if expected.to_dict() != actual.to_dict():
        raise ValueError('Merged CSV row counts do not match archive manifest.')
    if raw[KEY].isna().any() or raw[KEY].duplicated().any():
        raise ValueError('Missing or duplicated accession numbers.')
    raw['FILING_DATE'] = dates(raw['FILING_DATE'])
    if raw['FILING_DATE'].isna().any():
        raise ValueError('Missing or invalid filing dates: inspect source before labeling.')
    raw['CIK'] = clean_text(raw['CIK']).str.replace(r'^0+', '', regex=True)
    raw['FILE_NUM'] = clean_text(raw['FILE_NUM'])
    # Final day may not be fully covered; use a conservative cutoff.
    start = q.min().start_time.normalize()
    end = min(q.max().end_time.normalize(), raw['FILING_DATE'].max()) - pd.Timedelta(days=1)
    return raw, start, end


def build(raw, start, end, history_years=3, exclude_real_estate=False, *, label_windows=None):
    audit = {'raw_filings': int(len(raw)), 'coverage_start': str(start.date()),
             'conservative_coverage_end': str(end.date()), 'history_years': history_years,
             'exclude_real_estate': exclude_real_estate}
    new = clean_text(raw['SUBMISSIONTYPE']).str.upper().eq('D').fillna(False) & no(raw['ISAMENDMENT'])
    audit['initial_filings'] = int(new.sum())
    industry = clean_text(raw['INDUSTRYGROUPTYPE']).str.lower()
    fund = (industry.str.contains('pooled investment|investment fund', regex=True, na=False)
            | yes(raw['ISPOOLEDINVESTMENTFUNDTYPE']) | yes(raw['IS40ACT'])
            | clean_text(raw['INVESTMENTFUNDTYPE']).notna())
    eligible = new & yes(raw['ISEQUITYTYPE']) & ~fund & industry.notna()
    if exclude_real_estate:
        eligible &= ~industry.isin(['commercial', 'residential', 'other real estate', 'reits and finance', 'investing'])
    audit['new_nonfund_equity_filings'] = int(eligible.sum())
    sold = pd.to_numeric(raw['TOTALAMOUNTSOLD'], errors='coerce')
    sale = dates(raw['SALE_DATE'])
    eligible &= (sold.gt(0).fillna(False) & no(raw['ISBUSINESSCOMBINATIONTRANS'])
                 & ~yes(raw['YETTOOCCUR']) & sale.notna() & sale.le(raw['FILING_DATE'])
                 & raw['CIK'].str.fullmatch(r'\d{1,10}', na=False) & raw['FILE_NUM'].notna()
                 & raw['FILING_DATE'].between(start, end))
    d = raw.loc[eligible].copy()
    audit['positive_new_equity_filings_before_dedup'] = int(len(d))
    # FILE_NUM identifies an offering; repeated initial filings with the same
    # CIK and file number are counted once. Never use amendments as new rounds.
    d = d.sort_values(['FILING_DATE', KEY]).drop_duplicates(['CIK', 'FILE_NUM'], keep='first').copy()
    audit['distinct_observed_offerings'] = int(len(d))
    if d.empty:
        raise ValueError('No qualifying financing events.')
    f = pd.DataFrame(index=d.index)
    for old, new_name in zip([KEY, 'CIK', 'FILE_NUM', 'FILING_DATE'], ID):
        f[new_name] = d[old]
    for old, new_name in CAT.items():
        f[new_name] = clean_text(d[old])
    # Preserve missing amounts; do not treat indefinite offerings as zero.
    for old, new_name in NUM.items():
        v = pd.to_numeric(d[old], errors='coerce').astype(float)
        f[new_name] = v.where(v >= 0)
    # SEC security-type checkboxes: blank = not selected in observed schema.
    for old, new_name in FLAGS.items():
        f[new_name] = flag(d[old], blank_is_false=old.startswith('IS'))
    f.loc[f['has_nonaccredited_investors'].eq(0) & f['nonaccredited_investor_count'].isna(), 'nonaccredited_investor_count'] = 0
    f['filing_year'] = f['filing_date'].dt.year
    f['filing_month'] = f['filing_date'].dt.month
    age = f['filing_year'] - pd.to_numeric(d['YEAROFINC_VALUE_ENTERED'], errors='coerce')
    f['company_age'] = age.where(age.between(0, 200)).astype(float)
    f['days_from_first_sale_to_filing'] = (f['filing_date'] - sale.loc[d.index]).dt.days
    f['offering_amount_unavailable'] = f['offering_amount'].isna().astype(int)
    f['funding_completion_rate'] = ratio(f['amount_sold'], f['offering_amount'])
    f['average_investment'] = ratio(f['amount_sold'], f['investor_count'])
    f['nonaccredited_investor_share'] = ratio(f['nonaccredited_investor_count'], f['investor_count'])
    f['commission_share'] = ratio(f['sales_commission'], f['amount_sold'])
    f['log_amount_sold'] = np.log1p(f['amount_sold'])
    f['log_offering_amount'] = np.log1p(f['offering_amount'])
    # Aggregate dates to avoid using other same-day filings as historical facts.
    # Previous amounts are initial reported amounts, not final offering totals.
    daily = (f.groupby(['cik', 'filing_date'], as_index=False)
             .agg(day_count=('amount_sold', 'size'), day_amount=('amount_sold', 'sum'))
             .sort_values(['cik', 'filing_date']))
    g = daily.groupby('cik', sort=False)
    daily['previous_round_count'] = g['day_count'].cumsum() - daily['day_count']
    daily['previous_reported_funding'] = g['day_amount'].cumsum() - daily['day_amount']
    daily['previous_average_round_amount'] = ratio(daily['previous_reported_funding'], daily['previous_round_count'])
    daily['days_since_last_round'] = (daily['filing_date'] - g['filing_date'].shift(1)).dt.days
    daily['days_since_first_observed_round'] = (daily['filing_date'] - g['filing_date'].transform('min')).dt.days
    last_amount = g['day_amount'].shift(1)
    last_count = g['day_count'].shift(1)
    daily['previous_single_round_amount'] = last_amount.where(last_count.eq(1))
    next_date = g['filing_date'].shift(-1)
    deadline = daily['filing_date'] + pd.DateOffset(months=24)
    if label_windows is None:
        daily[TARGET] = (next_date.notna() & next_date.le(deadline)).astype(int)
    else:
        # Audit mode computes labels only for explicitly authorized anchor windows.
        authorized = pd.Series(False, index=daily.index)
        for lower, upper in label_windows:
            authorized |= daily['filing_date'].ge(lower) & daily['filing_date'].lt(upper)
        daily[TARGET] = pd.Series(pd.NA, index=daily.index, dtype='Int8')
        daily.loc[authorized, TARGET] = (
            next_date[authorized].notna() & next_date[authorized].le(deadline[authorized])).astype('Int8')
    daily['has_full_followup'] = deadline.le(end)
    f = f.merge(daily.drop(columns='day_amount'), on=['cik', 'filing_date'], validate='many_to_one')
    f['funding_growth_rate'] = ratio(f['amount_sold'], f['previous_single_round_amount']) - 1
    # Same-day multiple offerings are not model anchors, but are retained in history/targets.
    # Warm-up avoids calling the first observed event the true first-ever round.
    earliest = start + pd.DateOffset(years=history_years)
    f = f.loc[f['has_full_followup'] & f['filing_date'].ge(earliest) & f['day_count'].eq(1)].copy()
    f = f.drop(columns=['day_count', 'has_full_followup'])
    f = f.sort_values(['filing_date', 'accession_number']).reset_index(drop=True)
    features = [c for c in f if c not in ID + [TARGET]]
    f = f[ID + features + [TARGET]]
    labeled = f[TARGET].dropna()
    audit.update({'eligible_from': str(earliest.date()), 'last_eligible_date': str((end - pd.DateOffset(months=24)).date()),
                  'ml_rows': int(len(f)), 'unique_ml_ciks': int(f['cik'].nunique()),
                  'feature_count': len(features), 'positives': int(labeled.sum()),
                  'negatives': int(len(labeled)-labeled.sum()),
                  'positive_rate': float(labeled.mean()) if len(labeled) else None})
    return f, features, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2] / 'sec_form_d')
    p.add_argument('--history-years', type=int, default=3)
    p.add_argument('--exclude-real-estate', action='store_true', help='Optional narrower operating-company proxy; see audit.')
    args = p.parse_args()
    if args.history_years < 0:
        p.error('--history-years must be >= 0')
    raw, start, end = load(args.root/'output')
    f, features, audit = build(raw, start, end, args.history_years, args.exclude_real_estate)
    print(json.dumps(audit, indent=2))
    if f.empty:
        raise SystemExit('No eligible observations: download more consecutive years (history + 24-month follow-up). No ML dataset written.')
    if f[TARGET].nunique() < 2:
        raise SystemExit('Only one target class observed. No ML dataset written; inspect coverage and filtering.')
    out = args.root/'ml'
    out.mkdir(parents=True, exist_ok=True)
    f.to_csv(out/'funding_ml_dataset.csv.gz', index=False, compression='gzip')
    pd.DataFrame({'feature':features, 'type':['categorical' if c in CAT.values() else 'numeric' for c in features]}).to_csv(out/'feature_list.csv', index=False)
    (f[features].isna().mean().mul(100).rename('missing_pct').sort_values(ascending=False)
     .to_csv(out/'ml_missing_values.csv', header=True))
    (f.groupby(f['filing_date'].dt.year)[TARGET].agg(observations='size', positives='sum', positive_rate='mean')
     .to_csv(out/'target_by_year.csv'))
    (out/'ml_summary.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(f'\nML dataset: {out.resolve()}')
    print('Use feature_list.csv as the model input whitelist. Identifiers, filing_date and target must not be used as X.')
    print('Split chronologically with a 24-month label purge before training; fit preprocessing on train only.')


if __name__ == '__main__':
    main()
